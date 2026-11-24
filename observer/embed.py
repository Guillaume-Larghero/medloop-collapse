#!/usr/bin/env python3
"""observer/embed.py — embeddings with an observer model.

  --mode corpus --model medclip      reference corpus (train+validate studies of $DATA_CSV) + UMAP
  --mode run --model biomedclip      re-embed every image/report of a run folder with another observer
               (or medclip)

All other options are passed to that mode's parser (see --mode X --help).
"""

# ══════════════════════════════════════════════════════════════════════════════
#  --mode corpus: reference-corpus embeddings and UMAP (main_corpus)
# ══════════════════════════════════════════════════════════════════════════════

"""
Reference corpus: embed every train+val study for UMAP

Embeds every train+val study in processed_data.csv via MedCLIP and persists:
  reference_embeddings/img_embeds.npy        (N, 256) float32 L2-normed
  reference_embeddings/txt_embeds.npy        (N, 256) float32 L2-normed
  reference_embeddings/meta.csv              study_id, split, image_path, ...
  reference_embeddings/umap_img.pkl          fitted umap.UMAP for image space
  reference_embeddings/umap_txt.pkl          fitted umap.UMAP for text space
  reference_embeddings/umap_img_2d.npy       (N, 2) the train embedding in 2D
  reference_embeddings/umap_txt_2d.npy       (N, 2) the train embedding in 2D

Resume: if any .npy already exists, that stage is skipped.
Image embedding dominates wallclock (≈3-4 h on L40S for ~370k images at bs=64).
Text embedding adds ~15 min. UMAP fitting adds ~20 min for 50k subsample,
~hours for full corpus.

UMAP fitting uses a stratified random subsample of 50k by default — UMAP's
neighborhood structure stabilizes well before then, and full-corpus fits
balloon umap.transform() time during analysis. The full embeddings are still
saved and used for kNN density estimates.

Why both modalities: image and text live in the same 256-d MedCLIP-projected
space, but the training contrastive loss pulls paired (image, text) close —
it does NOT enforce that all images and all text occupy the same region.
Two separate phase portraits, one per modality, is the right framing.
"""

# ── repo bootstrap: every filesystem path comes from config.py (LOOP_ROOT, LOOP_SCRATCH) ──
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as repo_config  # noqa: E402
repo_config.setup_sys_path()
import argparse
import gc
import logging
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoTokenizer

DATA_CSV     = str(repo_config.DATA_CSV)
MEDCLIP_CKPT = str(repo_config.MEDCLIP_CKPT)
HF_HOME      = str(repo_config.HF_HOME)
OUT_DIR      = str(repo_config.REF_EMB_DIR)

os.environ["HF_HOME"]                = HF_HOME
os.environ["TOKENIZERS_PARALLELISM"] = "false"

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ── Same MedCLIP transform as the loop script (LANCZOS 512 + ImageNet norm) ───
MEDCLIP_TRANSFORM = transforms.Compose([
    transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.LANCZOS),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ══════════════════════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════════════════════

class CXRDataset(Dataset):
    """Lazy-loading; returns (image_tensor, idx). Idx is for re-aligning batches."""

    def __init__(self, image_paths):
        self.paths = image_paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert("RGB")
            return MEDCLIP_TRANSFORM(img), idx
        except Exception as e:
            # Return a sentinel; we'll mark these in post-processing.
            logger.warning(f"Failed to load {self.paths[idx]}: {e}")
            return torch.zeros(3, 512, 512), -idx - 1  # negative idx flags failure


# ══════════════════════════════════════════════════════════════════════════════
#  MEDCLIP LOAD
# ══════════════════════════════════════════════════════════════════════════════

def load_medclip(device):
    logger.info(f"Loading MedCLIP from {MEDCLIP_CKPT}")
    _obs = str(repo_config.REPO_DIR / "observer")   # observer/CLIP model library
    if sys.path[:1] != [_obs]:
        sys.path.insert(0, _obs)

    # Same shim as the loop script — bypass the torch>=2.6 safe-load check.
    try:
        import transformers.utils.import_utils as _tu
        import transformers.modeling_utils as _tmu
        _noop = lambda: None
        _tu.check_torch_load_is_safe  = _noop
        _tmu.check_torch_load_is_safe = _noop
    except Exception:
        pass

    from CLIP.config.config import Config
    from CLIP.model.clip_model import MedicalCLIP

    config = Config()
    config.data.IMAGE_SIZE        = 512
    config.data.COMBINE_SECTIONS  = False
    config.model.IMAGE_PRETRAINED = False

    model = MedicalCLIP(config)
    ckpt = torch.load(MEDCLIP_CKPT, map_location="cpu", weights_only=False)
    key = "model_state_dict" if "model_state_dict" in ckpt else "state_dict"
    model.load_state_dict(ckpt[key], strict=True)
    model = model.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")

    # Sanity check
    with torch.no_grad():
        dummy = torch.randn(1, 3, 512, 512).to(device)
        emb = model.encode_image(dummy)
    assert emb.shape == (1, 256) and abs(emb.norm().item() - 1.0) < 0.01

    logger.info(f"  ✓ MedCLIP loaded: epoch={ckpt.get('epoch','?')}")
    return model, tokenizer


# ══════════════════════════════════════════════════════════════════════════════
#  IMAGE EMBEDDING
# ══════════════════════════════════════════════════════════════════════════════

def embed_images(model, image_paths, *, device, batch_size=64, num_workers=4):
    """Streaming embed. Returns (N, 256) float32 + (N,) bool mask of successes."""
    n = len(image_paths)
    embeds = np.zeros((n, 256), dtype=np.float32)
    valid  = np.zeros(n, dtype=bool)

    ds = CXRDataset(image_paths)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    t0 = time.time()
    n_done = 0
    with torch.no_grad():
        for imgs, idxs in loader:
            imgs = imgs.to(device, non_blocking=True)
            embs = model.encode_image(imgs)  # (B, 256), L2-normed
            embs = embs.float().cpu().numpy()
            idxs = idxs.numpy()

            ok = idxs >= 0
            for j in range(len(idxs)):
                if ok[j]:
                    embeds[idxs[j]] = embs[j]
                    valid[idxs[j]]  = True

            n_done += imgs.shape[0]
            if n_done % (batch_size * 50) == 0:
                rate = n_done / (time.time() - t0)
                eta  = (n - n_done) / max(rate, 1e-9) / 60.0
                logger.info(f"  images: {n_done}/{n} ({100*n_done/n:.1f}%)  "
                            f"rate={rate:.1f} img/s  ETA={eta:.1f} min")

    n_failed = (~valid).sum()
    logger.info(f"  Done. Embedded {valid.sum()}/{n}; {n_failed} failed.")
    return embeds, valid


# ══════════════════════════════════════════════════════════════════════════════
#  TEXT EMBEDDING
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def embed_texts(model, tokenizer, texts, *, device, batch_size=128):
    """Pre-prepared text strings → (N, 256) float32 L2-normed, plus valid mask.

    Caller is responsible for whitespace normalization and empty-string
    fallback (mirroring MIMICCXRDataset._prepare_text). This function just
    tokenizes and embeds in batches.
    """
    n = len(texts)
    embeds = np.zeros((n, 256), dtype=np.float32)
    valid  = np.zeros(n, dtype=bool)

    t0 = time.time()
    for i in range(0, n, batch_size):
        batch = texts[i:i+batch_size]

        enc = tokenizer(
            batch,
            max_length=512,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        embs = model.encode_text(
            enc["input_ids"].to(device),
            enc["attention_mask"].to(device),
        ).float().cpu().numpy()

        embeds[i:i+len(batch)] = embs
        valid[i:i+len(batch)]  = True

        if (i // batch_size) % 50 == 0 and i > 0:
            rate = (i + len(batch)) / (time.time() - t0)
            eta = (n - i - len(batch)) / max(rate, 1e-9) / 60.0
            logger.info(f"  texts: {i+len(batch)}/{n} ({100*(i+len(batch))/n:.1f}%)  "
                        f"rate={rate:.1f}/s  ETA={eta:.1f} min")

    logger.info(f"  Done. Embedded {valid.sum()}/{n}")
    return embeds, valid


# ══════════════════════════════════════════════════════════════════════════════
#  UMAP
# ══════════════════════════════════════════════════════════════════════════════

def fit_umap(embeds, valid, *, name, fit_subsample=50_000, seed=42):
    """
    Fit UMAP on a stratified random subsample for tractable .transform() later.
    Project ALL valid embeddings into 2D using the fitted reducer.
    Save the reducer (pickle) and the 2D coords (.npy).
    """
    import umap

    logger.info(f"Fitting UMAP for {name} space...")
    valid_idx = np.where(valid)[0]
    n_valid   = len(valid_idx)
    n_fit     = min(fit_subsample, n_valid)

    rng     = np.random.default_rng(seed)
    fit_idx = rng.choice(valid_idx, size=n_fit, replace=False)
    logger.info(f"  Fitting on {n_fit}/{n_valid} valid embeddings")

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.1,
        metric="cosine",
        random_state=seed,
        verbose=True,
        low_memory=True,
    )
    t0 = time.time()
    reducer.fit(embeds[fit_idx])
    logger.info(f"  fit took {(time.time()-t0)/60:.1f} min")

    # Project all valid embeddings
    logger.info(f"  Projecting all {n_valid} valid embeddings to 2D")
    t0 = time.time()
    proj_2d_valid = reducer.transform(embeds[valid_idx])
    logger.info(f"  transform took {(time.time()-t0)/60:.1f} min")

    proj_2d = np.full((len(embeds), 2), np.nan, dtype=np.float32)
    proj_2d[valid_idx] = proj_2d_valid

    return reducer, proj_2d


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_csv",     type=str, default=DATA_CSV)
    p.add_argument("--out_dir",      type=str, default=OUT_DIR)
    p.add_argument("--splits",       nargs="+", default=["train", "validate"])
    p.add_argument("--batch_size",   type=int, default=64)
    p.add_argument("--num_workers",  type=int, default=4)
    p.add_argument("--umap_subsample", type=int, default=50_000,
                   help="UMAP fit on a random sample. Set 0 to fit on all valid.")
    p.add_argument("--seed",         type=int, default=42)
    p.add_argument("--max_n",        type=int, default=None,
                   help="DEBUG: cap total studies (default: all)")
    return p.parse_args()


def main_corpus():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    img_path  = os.path.join(args.out_dir, "img_embeds.npy")
    txt_path  = os.path.join(args.out_dir, "txt_embeds.npy")
    meta_path = os.path.join(args.out_dir, "meta.csv")
    img_um_path = os.path.join(args.out_dir, "umap_img.pkl")
    txt_um_path = os.path.join(args.out_dir, "umap_txt.pkl")
    img_2d_path = os.path.join(args.out_dir, "umap_img_2d.npy")
    txt_2d_path = os.path.join(args.out_dir, "umap_txt_2d.npy")
    valid_path  = os.path.join(args.out_dir, "valid_masks.npz")

    logger.info("=" * 60)
    logger.info("Reference corpus embedding")
    logger.info("=" * 60)

    # ── Load metadata ─────────────────────────────────────────────────────────
    if os.path.exists(meta_path):
        logger.info(f"Loading cached meta from {meta_path}")
        df = pd.read_csv(meta_path)
    else:
        logger.info(f"Reading {args.data_csv}")
        df = pd.read_csv(args.data_csv, low_memory=False)
        df = df[df["split"].isin(args.splits)].copy()
        # Mirror MedCLIP training filter exactly: matches MIMICCXRDataset which
        # casts the column to string and tests case-insensitively. Pandas may
        # read the column as either bool or string depending on csv layout.
        if "has_findings" in df.columns:
            mask = df["has_findings"].astype(str).str.lower().isin(["true", "1", "1.0"])
            df = df[mask]
        # processed_data.csv contains exactly one row per (study_id, AP-view
        # image) pair — already deduped at preprocessing time. No groupby
        # needed. Each row is one sample, identical to what MedCLIP training
        # consumed.
        df = df.reset_index(drop=True)
        if args.max_n:
            df = df.head(args.max_n).copy()
        df["row_idx"] = np.arange(len(df))
        df.to_csv(meta_path, index=False)
        logger.info(f"  Saved meta: {len(df)} rows → {meta_path}")
    n = len(df)
    logger.info(f"  Total studies in scope: {n}  (1 row = 1 study = 1 AP image)")
    logger.info(f"  Splits: {df['split'].value_counts().to_dict()}")

    # ── Load MedCLIP ──────────────────────────────────────────────────────────
    need_image_embed = not os.path.exists(img_path)
    need_text_embed  = not os.path.exists(txt_path)
    if not (need_image_embed or need_text_embed):
        logger.info("Image and text embeddings already cached — skipping MedCLIP load")
        model, tokenizer = None, None
    else:
        model, tokenizer = load_medclip(device)

    # ── Image embeddings ──────────────────────────────────────────────────────
    if need_image_embed:
        logger.info("\n" + "─" * 60)
        logger.info("Embedding images")
        logger.info("─" * 60)
        img_paths = df["image_path"].tolist()
        img_embeds, img_valid = embed_images(
            model, img_paths,
            device=device, batch_size=args.batch_size, num_workers=args.num_workers,
        )
        np.save(img_path, img_embeds)
        np.savez(valid_path,
                 img_valid=img_valid,
                 txt_valid=np.zeros(n, dtype=bool) if need_text_embed
                           else np.load(valid_path)["txt_valid"]
                                if os.path.exists(valid_path) else np.zeros(n, dtype=bool))
        logger.info(f"  Saved → {img_path}  shape={img_embeds.shape}")
        gc.collect(); torch.cuda.empty_cache()
    else:
        logger.info(f"Loading cached image embeddings: {img_path}")
        img_embeds = np.load(img_path)

    # ── Text embeddings ───────────────────────────────────────────────────────
    if need_text_embed:
        logger.info("\n" + "─" * 60)
        logger.info("Embedding texts")
        logger.info("─" * 60)
        if model is None:
            model, tokenizer = load_medclip(device)

        # Mirror MIMICCXRDataset._prepare_text() exactly:
        #   1. .strip() the FINDINGS string
        #   2. Empty / NaN → fallback string "No findings reported."
        #   3. Whitespace runs collapsed via ' '.join(text.split())
        # This guarantees every embedded text lives in the same distributional
        # region as the training data — empties → fallback embedding, all
        # texts whitespace-normalized.
        TEXT_FALLBACK = "No findings reported."
        raw = df["findings"].tolist()

        def prepare(t):
            if t is None or (isinstance(t, float) and np.isnan(t)):
                t = ""
            t = str(t).strip()
            t = t if t else TEXT_FALLBACK
            return " ".join(t.split())

        texts = [prepare(t) for t in raw]
        n_fallback = sum(1 for t in texts if t == TEXT_FALLBACK)
        logger.info(f"  Empty/NaN findings → fallback: {n_fallback}/{len(texts)}")

        txt_embeds, txt_valid = embed_texts(
            model, tokenizer, texts, device=device, batch_size=128,
        )
        np.save(txt_path, txt_embeds)
        # Update the valid masks file
        if os.path.exists(valid_path):
            old = np.load(valid_path)
            img_valid_save = old["img_valid"]
        else:
            img_valid_save = np.ones(n, dtype=bool)
        np.savez(valid_path, img_valid=img_valid_save, txt_valid=txt_valid)
        logger.info(f"  Saved → {txt_path}  shape={txt_embeds.shape}")
    else:
        logger.info(f"Loading cached text embeddings: {txt_path}")
        txt_embeds = np.load(txt_path)

    # Free MedCLIP — done with embeddings
    if model is not None:
        del model
        gc.collect(); torch.cuda.empty_cache()

    # ── Load valid masks ──────────────────────────────────────────────────────
    if os.path.exists(valid_path):
        masks = np.load(valid_path)
        img_valid = masks["img_valid"]
        txt_valid = masks["txt_valid"]
    else:
        img_valid = np.ones(n, dtype=bool)
        txt_valid = np.ones(n, dtype=bool)

    logger.info(f"\n  Image: {img_valid.sum()}/{n} valid embeddings")
    logger.info(f"  Text:  {txt_valid.sum()}/{n} valid embeddings")

    # ── UMAP fitting (image) ──────────────────────────────────────────────────
    if not os.path.exists(img_um_path) or not os.path.exists(img_2d_path):
        logger.info("\n" + "─" * 60)
        logger.info("Fitting UMAP — image space")
        logger.info("─" * 60)
        sub = args.umap_subsample if args.umap_subsample > 0 else len(img_embeds)
        reducer_img, img_2d = fit_umap(
            img_embeds, img_valid,
            name="image", fit_subsample=sub, seed=args.seed,
        )
        with open(img_um_path, "wb") as f:
            pickle.dump(reducer_img, f)
        np.save(img_2d_path, img_2d)
        logger.info(f"  Saved → {img_um_path}")
        logger.info(f"  Saved → {img_2d_path}  shape={img_2d.shape}")
    else:
        logger.info(f"UMAP-img already cached: {img_um_path}")

    # ── UMAP fitting (text) ───────────────────────────────────────────────────
    if not os.path.exists(txt_um_path) or not os.path.exists(txt_2d_path):
        logger.info("\n" + "─" * 60)
        logger.info("Fitting UMAP — text space")
        logger.info("─" * 60)
        sub = args.umap_subsample if args.umap_subsample > 0 else len(txt_embeds)
        reducer_txt, txt_2d = fit_umap(
            txt_embeds, txt_valid,
            name="text", fit_subsample=sub, seed=args.seed,
        )
        with open(txt_um_path, "wb") as f:
            pickle.dump(reducer_txt, f)
        np.save(txt_2d_path, txt_2d)
        logger.info(f"  Saved → {txt_um_path}")
        logger.info(f"  Saved → {txt_2d_path}  shape={txt_2d.shape}")
    else:
        logger.info(f"UMAP-txt already cached: {txt_um_path}")

    logger.info("\n" + "=" * 60)
    logger.info("PREFLIGHT COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Outputs in: {args.out_dir}")


# ══════════════════════════════════════════════════════════════════════════════
#  Observer wrappers (MedCLIP-XR-512, BiomedCLIP, open_clip models)
# ══════════════════════════════════════════════════════════════════════════════

"""
Unified encoder interface for MedCLIP, BiomedCLIP, and LAION CLIP.
"""

# ── repo bootstrap: every filesystem path comes from config.py (LOOP_ROOT, LOOP_SCRATCH) ──
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as repo_config  # noqa: E402
repo_config.setup_sys_path()
import logging
import sys
from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

BASE_DIR = str(repo_config.LOOP_ROOT)
MEDCLIP_CKPT = str(repo_config.MEDCLIP_CKPT)

# MedCLIP image transform (512×512 LANCZOS)
MEDCLIP_TRANSFORM = transforms.Compose([
    transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.LANCZOS),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class EncoderHandle(ABC):
    """Abstract base for a normalized embedding encoder."""

    dim: int

    @abstractmethod
    def embed_images(self, pil_images: list[Image.Image]) -> np.ndarray:
        """Embed PIL images to (B, dim) L2-normalized numpy array."""
        pass

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed text strings to (B, dim) L2-normalized numpy array."""
        pass


class MedCLIPEncoder(EncoderHandle):
    """MedCLIP encoder wrapper."""

    def __init__(self, model, tokenizer, device: torch.device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()
        self.dim = 256

        logger.info(f"MedCLIP embedding dim: {self.dim}")

    def embed_images(self, pil_images: list[Image.Image]) -> np.ndarray:
        """Embed images to (B, 256) L2-normalized."""
        embeddings = []
        for img in pil_images:
            if img.mode != "RGB":
                img = img.convert("RGB")
            tensor = MEDCLIP_TRANSFORM(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                emb = self.model.encode_image(tensor).squeeze(0).float()
            embeddings.append(emb.cpu().numpy())
        return np.array(embeddings)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed texts to (B, 256) L2-normalized."""
        embeddings = []
        for text in texts:
            enc = self.tokenizer(text, max_length=512, padding="max_length",
                               truncation=True, return_tensors="pt")
            with torch.no_grad():
                emb = self.model.encode_text(
                    enc["input_ids"].to(self.device),
                    enc["attention_mask"].to(self.device),
                ).squeeze(0).float()
            embeddings.append(emb.cpu().numpy())
        return np.array(embeddings)


class OpenCLIPEncoder(EncoderHandle):
    """Generic OpenCLIP encoder (BiomedCLIP, LAION CLIP, etc.)."""

    def __init__(self, model, preprocess, tokenizer, device: torch.device, context_length: int = None):
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.device = device
        self.context_length = context_length or 77  # Default CLIP context length
        self.model.eval()

        # Infer embedding dim from a dummy forward pass
        with torch.no_grad():
            dummy_img = torch.randn(1, 3, 224, 224).to(device)
            dummy_text = self.tokenizer(["test"], context_length=self.context_length).to(device)
            img_feat = self.model.encode_image(dummy_img)
            txt_feat = self.model.encode_text(dummy_text)
        self.dim = img_feat.shape[-1]
        logger.info(f"OpenCLIP embedding dim: {self.dim}, context_length: {self.context_length}")

    def embed_images(self, pil_images: list[Image.Image]) -> np.ndarray:
        """Embed images to (B, dim) L2-normalized."""
        # Ensure all images are RGB
        rgb_images = []
        for img in pil_images:
            if img.mode != "RGB":
                img = img.convert("RGB")
            rgb_images.append(img)

        # Preprocess each image using the model's preprocess function
        img_tensors = torch.stack(
            [self.preprocess(img).to(self.device) for img in rgb_images]
        )
        with torch.no_grad():
            embeddings = self.model.encode_image(img_tensors)  # (B, dim)
            embeddings = F.normalize(embeddings, p=2, dim=-1)  # L2-normalize
        return embeddings.float().cpu().numpy()

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed texts to (B, dim) L2-normalized."""
        # Tokenize with model's context length
        tokens = self.tokenizer(texts, context_length=self.context_length).to(self.device)
        with torch.no_grad():
            embeddings = self.model.encode_text(tokens)  # (B, dim)
            embeddings = F.normalize(embeddings, p=2, dim=-1)  # L2-normalize
        return embeddings.float().cpu().numpy()


def load_encoder(
    name: Literal["medclip", "biomedclip", "laion"], device: torch.device
) -> EncoderHandle:
    """Load an encoder by name and return a normalized EncoderHandle.

    Args:
        name: "medclip", "biomedclip", or "laion"
        device: torch device to load model on

    Returns:
        EncoderHandle with embed_images and embed_texts methods
    """
    if name == "medclip":
        logger.info(f"Loading MedCLIP from {MEDCLIP_CKPT}")
        _obs = str(repo_config.REPO_DIR / "observer")   # observer/CLIP model library
        if sys.path[:1] != [_obs]:
            sys.path.insert(0, _obs)

        # Bypass torch.load safety checks for trusted local weights
        try:
            import transformers.utils.import_utils as _tu
            import transformers.modeling_utils as _tmu
            _noop = lambda: None
            _tu.check_torch_load_is_safe = _noop
            _tmu.check_torch_load_is_safe = _noop
        except Exception:
            pass

        from CLIP.config.config import Config
        from CLIP.model.clip_model import MedicalCLIP

        config = Config()
        config.data.IMAGE_SIZE = 512
        config.data.COMBINE_SECTIONS = False  # FINDINGS only
        config.model.IMAGE_PRETRAINED = False

        model = MedicalCLIP(config)
        ckpt = torch.load(MEDCLIP_CKPT, map_location="cpu", weights_only=False)
        key = "model_state_dict" if "model_state_dict" in ckpt else "state_dict"
        model.load_state_dict(ckpt[key], strict=True)
        model = model.to(device).eval()

        logger.info(f"MedCLIP loaded: epoch={ckpt.get('epoch','?')}")

        tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
        return MedCLIPEncoder(model, tokenizer, device)

    elif name == "biomedclip":
        logger.info("Loading BiomedCLIP...")
        from open_clip import create_model_from_pretrained, get_tokenizer

        model, preprocess = create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        tokenizer = get_tokenizer(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        model = model.to(device).eval()
        logger.info("BiomedCLIP loaded successfully")
        return OpenCLIPEncoder(model, preprocess, tokenizer, device, context_length=256)

    elif name == "laion":
        logger.info("Loading LAION CLIP-ViT-B-32...")
        from open_clip import create_model_from_pretrained, get_tokenizer

        model, preprocess = create_model_from_pretrained(
            "hf-hub:laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
        )
        tokenizer = get_tokenizer("hf-hub:laion/CLIP-ViT-B-32-laion2B-s34B-b79K")
        model = model.to(device).eval()
        logger.info("LAION CLIP loaded successfully")
        return OpenCLIPEncoder(model, preprocess, tokenizer, device, context_length=77)

    else:
        raise ValueError(f"Unknown encoder: {name}. Choose 'medclip', 'biomedclip', or 'laion'")


# ══════════════════════════════════════════════════════════════════════════════
#  --mode run: re-embed a run folder with an observer (main_run)
# ══════════════════════════════════════════════════════════════════════════════

"""
Batched embedding driver for BiomedCLIP and LAION CLIP.

Re-embeds all generated images and reports from chexgen_long trajectories
using alternative encoders. Outputs embeddings in the same format as the
MedCLIP embeddings of the loop (anchor_*.npy, img_embed_iter_*.npy, text_embed_iter_*.npy).

Resumable: skips any (study, artifact) pair whose output .npy already exists.
"""

# ── repo bootstrap: every filesystem path comes from config.py (LOOP_ROOT, LOOP_SCRATCH) ──
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as repo_config  # noqa: E402
repo_config.setup_sys_path()
import argparse
import json
import logging
import os
from glob import glob
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

# (was: from encoder_wrappers import load_encoder — same module now)

import torch

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

DEFAULT_INPUT = str(repo_config.RESULTS_DIR / "chexgen_long")
DEFAULT_OUTPUT = str(repo_config.RESULTS_DIR)


def find_studies(input_dir):
    """Find all numeric-ID study directories."""
    study_dirs = sorted(
        [d for d in glob(os.path.join(input_dir, "*"))
         if os.path.isdir(d) and os.path.basename(d).isdigit()]
    )
    return study_dirs


def build_worklist(input_dir, output_dir, encoder_name):
    """Build a resumable worklist of (study_id, artifact_type, source_path, dest_path)."""
    study_dirs = find_studies(input_dir)
    worklist = []

    for study_dir in study_dirs:
        study_id = os.path.basename(study_dir)
        output_study_dir = os.path.join(output_dir, study_id)
        os.makedirs(output_study_dir, exist_ok=True)

        # Anchor image
        gt_image_path = os.path.join(study_dir, "gt_image.png")
        anchor_img_dest = os.path.join(output_study_dir, "anchor_img_embed.npy")
        if os.path.exists(gt_image_path) and not os.path.exists(anchor_img_dest):
            worklist.append(
                (study_id, "anchor_image", gt_image_path, anchor_img_dest)
            )

        # Anchor text
        gt_findings_path = os.path.join(study_dir, "gt_findings.txt")
        anchor_txt_dest = os.path.join(output_study_dir, "anchor_text_embed.npy")
        if os.path.exists(gt_findings_path) and not os.path.exists(anchor_txt_dest):
            worklist.append(
                (study_id, "anchor_text", gt_findings_path, anchor_txt_dest)
            )

        # Iterate 0-100
        for k in range(101):
            # Image iteration
            gen_img_path = os.path.join(study_dir, f"gen_iter_{k:03d}.png")
            img_embed_dest = os.path.join(
                output_study_dir, f"img_embed_iter_{k:03d}.npy"
            )
            if os.path.exists(gen_img_path) and not os.path.exists(img_embed_dest):
                worklist.append(
                    (study_id, f"image_iter_{k:03d}", gen_img_path, img_embed_dest)
                )

            # Text iteration
            findings_path = os.path.join(study_dir, f"findings_iter_{k:03d}.txt")
            txt_embed_dest = os.path.join(
                output_study_dir, f"text_embed_iter_{k:03d}.npy"
            )
            if os.path.exists(findings_path) and not os.path.exists(
                txt_embed_dest
            ):
                worklist.append(
                    (study_id, f"text_iter_{k:03d}", findings_path, txt_embed_dest)
                )

    return worklist


def embed_batch_images(encoder, image_paths, dest_paths):
    """Embed a batch of images."""
    pil_images = []
    valid_indices = []

    for i, path in enumerate(image_paths):
        try:
            img = Image.open(path).convert("RGB")
            pil_images.append(img)
            valid_indices.append(i)
        except Exception as e:
            logger.error(f"Failed to load image {path}: {e}")

    if not pil_images:
        return

    embeddings = encoder.embed_images(pil_images)  # (B, dim)

    for j, i in enumerate(valid_indices):
        np.save(dest_paths[i], embeddings[j])


def embed_batch_texts(encoder, texts, dest_paths):
    """Embed a batch of texts."""
    valid_texts = []
    valid_indices = []

    for i, text in enumerate(texts):
        if text and len(text.strip()) > 0:
            valid_texts.append(text.strip())
            valid_indices.append(i)
        else:
            logger.warning(f"Skipping empty text at index {i}")

    if not valid_texts:
        return

    embeddings = encoder.embed_texts(valid_texts)  # (B, dim)

    for j, i in enumerate(valid_indices):
        np.save(dest_paths[i], embeddings[j])


def process_worklist(worklist, encoder, batch_size=64):
    """Process worklist in batches, separating images and texts."""
    image_batch = []
    image_batch_dests = []
    text_batch = []
    text_batch_dests = []

    pbar = tqdm(worklist, desc=f"Embedding with {encoder.__class__.__name__}")

    for study_id, artifact_type, src_path, dest_path in pbar:
        try:
            if artifact_type == "anchor_image":
                img = Image.open(src_path).convert("RGB")
                emb = encoder.embed_images([img])[0]
                np.save(dest_path, emb)

            elif artifact_type == "anchor_text":
                with open(src_path, "r") as f:
                    text = f.read().strip()
                emb = encoder.embed_texts([text])[0]
                np.save(dest_path, emb)

            elif artifact_type.startswith("image_iter_"):
                image_batch.append(src_path)
                image_batch_dests.append(dest_path)

                if len(image_batch) >= batch_size:
                    embed_batch_images(encoder, image_batch, image_batch_dests)
                    image_batch = []
                    image_batch_dests = []

            elif artifact_type.startswith("text_iter_"):
                with open(src_path, "r") as f:
                    text = f.read().strip()
                text_batch.append(text)
                text_batch_dests.append(dest_path)

                if len(text_batch) >= batch_size:
                    embed_batch_texts(encoder, text_batch, text_batch_dests)
                    text_batch = []
                    text_batch_dests = []

        except Exception as e:
            logger.error(f"Error processing {study_id}/{artifact_type}: {e}")

    # Flush remaining batches
    if image_batch:
        embed_batch_images(encoder, image_batch, image_batch_dests)
    if text_batch:
        embed_batch_texts(encoder, text_batch, text_batch_dests)

    pbar.close()


def main_run():
    parser = argparse.ArgumentParser(
        description="Re-embed generated images/reports with alternative encoders"
    )
    parser.add_argument(
        "--encoder",
        choices=["medclip", "biomedclip"],   # paper: biomedclip; medclip via MedCLIPEncoder; laion (unused) dropped
        required=True,
        help="Encoder to use (biomedclip or laion)",
    )
    parser.add_argument(
        "--input_dir",
        default=DEFAULT_INPUT,
        help="Input directory (chexgen_long)",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory (default: $RESULTS_DIR/embeddings_<encoder>/)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for embedding",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for model (cuda or cpu)",
    )

    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = os.path.join(
            DEFAULT_OUTPUT, f"embeddings_{args.encoder}"
        )

    os.makedirs(args.output_dir, exist_ok=True)

    logger.info(f"Input directory: {args.input_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Encoder: {args.encoder}")
    logger.info(f"Device: {args.device}")

    # Load encoder
    device = torch.device(args.device)
    encoder = load_encoder(args.encoder, device)

    # Build resumable worklist
    logger.info("Building worklist...")
    worklist = build_worklist(args.input_dir, args.output_dir, args.encoder)
    logger.info(f"Worklist size: {len(worklist)} items")

    if len(worklist) == 0:
        logger.info("No items to process (all already embedded)")
        return

    # Process worklist
    logger.info("Starting embedding...")
    process_worklist(worklist, encoder, batch_size=args.batch_size)

    logger.info("Embedding complete!")


def embed_main():
    import sys
    argv = sys.argv[1:]
    def take(flag, default=None):
        if flag in argv:
            i = argv.index(flag); v = argv[i + 1]; del argv[i:i + 2]; return v
        return default
    mode, model = take("--mode"), take("--model", "medclip")
    if mode == "corpus":
        if model != "medclip":
            raise SystemExit("--mode corpus supports --model medclip only (the reference corpus of the paper)")
        sys.argv = [sys.argv[0]] + argv
        main_corpus()
    elif mode == "run":
        sys.argv = [sys.argv[0], "--encoder", model] + argv
        main_run()
    else:
        raise SystemExit("usage: embed.py --mode corpus|run --model medclip|biomedclip [options]")


if __name__ == "__main__":
    embed_main()
