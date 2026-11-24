#!/usr/bin/env python3
"""
run_loop.py — every generation experiment of the paper (MAIRA-2 or CheXagent-2-3b ↔ ChexGen,
MedCLIP-XR-512 observer).

Pipeline per study, per iteration k = 0..K (k = 0 is the first round trip; its input is the real
image): report model (image → FINDINGS) → ChexGen (FINDINGS → image) → MedCLIP embeddings of both.
Per-study output layout: gt_image.png, gt_findings.txt, anchor_{img,text}_embed.npy,
gen_iter_NNN.png, findings_iter_NNN.txt, {img,text}_embed_iter_NNN.npy, metrics.json; summary.json
in --out_dir at the end.

  main run        python loop/run_loop.py --studies all --K 100 --out_dir $RESULTS_DIR/chexgen_long
  Lyapunov        ... --studies <20 anchors> --K 100 --noise_replicates 10   (anchor_<sid>/seed_NN/)
  sampler sweeps  ... --studies <20 anchors> --K 5 --cfg_scale 2.0 --out_dir .../cfg_2.0
                  ... --steps 25 --out_dir .../steps_025 ; then --sweep_summary .../chexgen_cfg_sweep
  second pair     ... --report_model chexagent --studies <100 anchors> --K 100   (chexagent_env)
  isolated rng    add --isolated_rng to make each trajectory reproducible from its seed alone (off in the paper)
  resume          add --resume: continue each partial trajectory from its last complete iteration,
                  using that iteration's generated image as input and the per-study seed.

Seeding (one scheme): study_seed = (42 + int(sha256(key)[:8], 16)) & 0x7FFFFFFF with key = study id
(replicate 0) or "<study id>/rep<r>" (noise replicate r >= 1); iteration k uses study_seed + k.
The seed regimes of the released runs (first 100 studies, 7 resumed studies, Lyapunov and sweep runs)
are documented in docs/RUN_NOTES.md.

Sections: models and loop core (MedCLIP, MAIRA-2, ChexGenWrapper, load_chexgen, run_self_test, run_loop);
CheXagent-2-3b report model; long-horizon continuation (load_existing_metrics, run_long_loop); run summaries;
sweep summaries; study selection, study_seed(), resume and the command line.
"""


# ══════════════════════════════════════════════════════════════════════════════
#  Models and loop core: bootstrap, paths, mmcv stub, transforms, MedCLIP, MAIRA-2, ChexGenWrapper, load_chexgen, run_self_test, run_loop
# ══════════════════════════════════════════════════════════════════════════════

# ── repo bootstrap: every filesystem path comes from config.py (LOOP_ROOT, LOOP_SCRATCH) ──
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as repo_config  # noqa: E402
repo_config.setup_sys_path()
import argparse
import gc
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR     = str(repo_config.LOOP_ROOT)
DATA_CSV     = str(repo_config.DATA_CSV)
MEDCLIP_CKPT = str(repo_config.MEDCLIP_CKPT)
CHEXGEN_DIR  = str(repo_config.CHEXGEN_DIR)
CHEXGEN_CFG  = f"{CHEXGEN_DIR}/configs/model.py"
CHEXGEN_CKPT = f"{CHEXGEN_DIR}/weights/finetune_impression_512.pth"
HF_HOME      = str(repo_config.HF_HOME)

os.environ["HF_HOME"]                = HF_HOME
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ── mmcv stub ─────────────────────────────────────────────────────────────────
# radiffuser.utils.logger does `from mmcv.utils.logging import logger_initialized`
# at import time. We never call get_root_logger from radiffuser anywhere in the
# inference path — but the import is eager. mmcv has a heavy CUDA-compiled build
# that is hard to install on a cluster; instead we pre-register a fake module hierarchy so the
# import succeeds without installing the real package.
import sys as _sys
import types as _types
if "mmcv" not in _sys.modules:
    _mmcv_logging = _types.ModuleType("mmcv.utils.logging")
    _mmcv_logging.logger_initialized = {}
    _mmcv_utils = _types.ModuleType("mmcv.utils")
    _mmcv_utils.logging = _mmcv_logging
    _mmcv = _types.ModuleType("mmcv")
    _mmcv.utils = _mmcv_utils
    _sys.modules["mmcv"]               = _mmcv
    _sys.modules["mmcv.utils"]         = _mmcv_utils
    _sys.modules["mmcv.utils.logging"] = _mmcv_logging

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# Speed knobs from ChexGen sample.py
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32       = True


# ══════════════════════════════════════════════════════════════════════════════
#  IMAGE TRANSFORMS
# ══════════════════════════════════════════════════════════════════════════════

# MedCLIP: direct LANCZOS resize to 512px + ImageNet normalisation.
# ChexGen output is already 512×512 → for generated images this resize is a no-op.
# GT images (~2735×2790 in MIMIC-CXR JPG) get downsampled identically.
MEDCLIP_TRANSFORM = transforms.Compose([
    transforms.Resize(
        (512, 512),
        interpolation=transforms.InterpolationMode.LANCZOS,
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def resize_for_maira(img: Image.Image) -> Image.Image:
    """518×518 LANCZOS — MAIRA-2 processor native resolution."""
    return img.resize((518, 518), Image.LANCZOS)


def latent_image_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    """
    VAE-decoded tensor (1,3,512,512) in [-1, 1] → PIL RGB 512×512.

    Mirrors torchvision.utils.save_image(normalize=True, value_range=(-1, 1))
    behaviour. Returns RGB even though radiographs are intrinsically 1-channel:
    MedCLIP and MAIRA-2 both expect 3-channel input.
    """
    assert image_tensor.shape == (1, 3, 512, 512), \
        f"unexpected VAE output shape: {tuple(image_tensor.shape)}"
    t = image_tensor.squeeze(0).clamp(-1.0, 1.0)
    t = (t + 1.0) / 2.0                                    # [0, 1]
    arr = (t * 255.0).byte().permute(1, 2, 0).cpu().numpy()  # (512, 512, 3) uint8
    return Image.fromarray(arr, mode="RGB")


# ══════════════════════════════════════════════════════════════════════════════
#  MEDCLIP
# ══════════════════════════════════════════════════════════════════════════════

def load_medclip(device: torch.device):
    """Load MedCLIP from checkpoint with all config overrides applied."""
    logger.info(f"Loading MedCLIP from {MEDCLIP_CKPT}")
    _obs = str(repo_config.REPO_DIR / "observer")   # observer/CLIP model library
    if sys.path[:1] != [_obs]:
        sys.path.insert(0, _obs)

    # Bio_ClinicalBERT ships only pytorch_model.bin (no safetensors).
    # transformers enforces torch >= 2.6 before calling torch.load (CVE-2025-32434).
    # loop_env has torch 2.5.1. These are trusted local weights — safe to bypass.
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
    config.data.COMBINE_SECTIONS  = False  # FINDINGS only
    config.model.IMAGE_PRETRAINED = False  # loading weights from checkpoint

    model = MedicalCLIP(config)
    ckpt = torch.load(MEDCLIP_CKPT, map_location="cpu", weights_only=False)
    key = "model_state_dict" if "model_state_dict" in ckpt else "state_dict"
    model.load_state_dict(ckpt[key], strict=True)
    model = model.to(device).eval()

    logger.info(f"  MedCLIP loaded: epoch={ckpt.get('epoch','?')}  "
                f"val_loss={ckpt.get('val_loss','?')}")

    with torch.no_grad():
        dummy = torch.randn(1, 3, 512, 512).to(device)
        emb   = model.encode_image(dummy)
    assert emb.shape == (1, 256), f"Unexpected embed shape: {emb.shape}"
    assert abs(emb.norm(dim=1).item() - 1.0) < 0.01, "Embedding not L2-normalised"
    logger.info(f"  ✓ embed shape={tuple(emb.shape)}  norm={emb.norm(dim=1).item():.4f}")

    tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
    return model, config, tokenizer


@torch.no_grad()
def embed_image(model, pil_img: Image.Image, device: torch.device) -> torch.Tensor:
    """PIL RGB → (256,) L2-normalised float32 tensor on CPU."""
    tensor = MEDCLIP_TRANSFORM(pil_img.convert("RGB")).unsqueeze(0).to(device)
    return model.encode_image(tensor).squeeze(0).float().cpu()


@torch.no_grad()
def embed_text(model, tokenizer, text: str, device: torch.device) -> torch.Tensor:
    """FINDINGS string → (256,) L2-normalised float32 tensor on CPU."""
    enc = tokenizer(text, max_length=512, padding="max_length",
                    truncation=True, return_tensors="pt")
    emb = model.encode_text(
        enc["input_ids"].to(device),
        enc["attention_mask"].to(device),
    )
    return emb.squeeze(0).float().cpu()


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())


# ══════════════════════════════════════════════════════════════════════════════
#  MAIRA-2
# ══════════════════════════════════════════════════════════════════════════════

def load_maira():
    """
    Load MAIRA-2 from local HF snapshot, keeping model on CPU.

    Notes:
    1. Local snapshot path — bypasses HF hub lookup which fails on compute nodes.
    2. num_additional_image_tokens=1 — MAIRA-2 DINO encoder has a CLS token.
       Without this, newer transformers raises a token/feature count mismatch.
    3. Model kept on CPU and placed on the GPU only during inference (~13 s).
    4. transformers==4.51.3 required.
    """
    import glob
    logger.info("Loading MAIRA-2 (local snapshot, CPU)...")

    snapshot_pattern = os.path.join(
        HF_HOME, "hub", "models--microsoft--maira-2", "snapshots", "*"
    )
    snapshots = sorted(glob.glob(snapshot_pattern))
    if not snapshots:
        raise RuntimeError(
            f"MAIRA-2 snapshot not found.\nExpected: {snapshot_pattern}"
        )
    model_path = snapshots[-1]
    logger.info(f"  Snapshot: {model_path}")

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.float16,
    ).eval()

    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
        num_additional_image_tokens=1,
    )
    logger.info("  ✓ MAIRA-2 ready (on CPU)")

    class MAIRAWrapper:
        def __init__(self, model, processor):
            self.model     = model
            self.processor = processor

        def generate_report(self, image_path, indication=None):
            frontal   = Image.open(image_path).convert("RGB")
            processed = self.processor.format_and_preprocess_reporting_input(
                current_frontal=frontal,
                current_lateral=None,
                prior_frontal=None,
                indication=indication,
                technique=None,
                comparison=None,
                prior_report=None,
                return_tensors="pt",
                get_grounding=False,
            )
            inf_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(inf_device)
            processed = {k: v.to(inf_device) for k, v in processed.items()}
            with torch.no_grad():
                output_ids = self.model.generate(
                    **processed, max_new_tokens=300, use_cache=True,
                )
            self.model.to("cpu")
            torch.cuda.empty_cache()

            prompt_len = processed["input_ids"].shape[-1]
            decoded    = self.processor.decode(
                output_ids[0][prompt_len:], skip_special_tokens=True
            ).lstrip()
            prediction = self.processor.convert_output_to_plaintext_or_grounded_sequence(
                decoded
            )
            findings = prediction if isinstance(prediction, str) else str(prediction)
            findings = findings.strip() or "No findings reported."

            class _R: pass
            r = _R(); r.findings = findings
            return r

    return MAIRAWrapper(model, processor)


def run_maira(generator, pil_img: Image.Image) -> str:
    """PIL image → FINDINGS string via 518×518 LANCZOS input."""
    import tempfile
    img_518 = resize_for_maira(pil_img.convert("RGB"))
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = tmp.name
    img_518.save(tmp_path, format="JPEG", quality=95)
    try:
        return generator.generate_report(image_path=tmp_path).findings
    finally:
        os.remove(tmp_path)


# ══════════════════════════════════════════════════════════════════════════════
#  ChexGen
# ══════════════════════════════════════════════════════════════════════════════

class ChexGenWrapper:
    """
    Self-contained ChexGen inference wrapper that mirrors the upstream
    tools/sample.py logic without the DDP launch wrapper.

    Components:
      - dit       : DiT_XL_2 (FP32) on GPU
      - vae       : SD-VAE-ft-ema (FP32) on GPU
      - t5        : T5Embedder (BF16) on GPU; provides clean_caption + tokenize + encode
      - diffusion : SpacedDiffusion at the requested num_sampling_steps
      - latent_size, token_num : pulled from the config
    """

    def __init__(self, dit, vae, t5_embedder, diffusion, latent_size, token_num, device):
        self.dit         = dit
        self.vae         = vae
        self.t5          = t5_embedder
        self.diffusion   = diffusion
        self.latent_size = latent_size
        self.token_num   = token_num
        self.device      = device

    def _count_natural_tokens(self, text: str) -> int:
        """Token count without truncation, after T5 cleaning."""
        cleaned = self.t5.text_preprocessing(text)
        toks = self.t5.tokenizer(
            cleaned, padding=False, truncation=False,
            add_special_tokens=True, return_tensors="pt",
        )
        return int(toks["input_ids"].shape[-1])

    @torch.no_grad()
    def generate(self, findings_text: str, *, seed: int, num_steps: int,
                 cfg_scale: float) -> tuple:
        """
        FINDINGS string → (PIL RGB 512×512, diag dict).

        Diagnostics returned cover everything we want to track in the pilot:
        cleaning, tokenization, truncation, latent shape, value range, timings.
        """
        diag = {
            "input": {
                "raw_chars":  len(findings_text),
                "raw_words":  len(findings_text.split()),
            },
            "t5": {},
            "chexgen": {
                "cfg_scale": float(cfg_scale),
                "num_steps": int(num_steps),
                "seed":      int(seed),
            },
        }

        # ── T5 cleaning + tokenization diagnostics ────────────────────────────
        cleaned = self.t5.text_preprocessing(findings_text)
        diag["input"]["cleaned"]       = cleaned
        diag["input"]["cleaned_chars"] = len(cleaned)

        natural_tokens = self._count_natural_tokens(findings_text)
        used_tokens    = min(natural_tokens, self.token_num)
        was_truncated  = natural_tokens > self.token_num
        diag["t5"]["natural_token_count"] = natural_tokens
        diag["t5"]["used_token_count"]    = used_tokens
        diag["t5"]["was_truncated"]       = bool(was_truncated)
        diag["t5"]["tokens_lost"]         = max(0, natural_tokens - self.token_num)

        # ── T5 encoding ───────────────────────────────────────────────────────
        t0 = time.time()
        caption_embs, emb_masks = self.t5.get_text_embeddings(
            [findings_text], token_nums=self.token_num,
        )
        # caption_embs: (1, 120, 4096) BF16  →  cast to FP32 for the FP32 DiT MLP
        caption_embs = caption_embs.float()
        diag["t5"]["wallclock_s"] = round(time.time() - t0, 3)
        diag["t5"]["embed_shape"] = list(caption_embs.shape)
        diag["t5"]["mask_shape"]  = list(emb_masks.shape)

        # CFG batch construction (mirror sample.py exactly)
        # caption_embs[:, None] : (1, 1, 120, 4096)
        # null_y                 : (1, 1, 120, 4096) — pre-learned null embedding
        # y_cfg                  : (2, 1, 120, 4096) — [cond ; null]
        caption_embs = caption_embs[:, None]
        null_y = self.dit.y_embedder.y_embedding[None].repeat(1, 1, 1)[:, None]
        y_cfg = torch.cat([caption_embs, null_y], dim=0)

        # Initial noise (same noise in both halves; forward_with_cfg re-duplicates anyway)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        z = torch.randn(
            1, 4, self.latent_size, self.latent_size,
            device=self.device, generator=gen,
        ).repeat(2, 1, 1, 1)

        diag["chexgen"]["latent_shape"] = list(z.shape)

        # ── Diffusion sampling ────────────────────────────────────────────────
        model_kwargs = dict(y=y_cfg, cfg_scale=cfg_scale, mask=emb_masks)
        t0 = time.time()
        samples = self.diffusion.p_sample_loop(
            self.dit.forward_with_cfg,
            z.shape, z,
            clip_denoised=False,
            model_kwargs=model_kwargs,
            progress=False,
            device=self.device,
        )
        torch.cuda.synchronize()
        diag["chexgen"]["sampling_wallclock_s"] = round(time.time() - t0, 3)

        # Take conditional half, decode through VAE
        samples = samples.chunk(2, dim=0)[0]                 # (1, 4, 64, 64)
        t0 = time.time()
        decoded = self.vae.decode(samples / 0.18215).sample  # (1, 3, 512, 512), [-1,1]
        torch.cuda.synchronize()
        diag["chexgen"]["vae_decode_wallclock_s"] = round(time.time() - t0, 3)
        diag["chexgen"]["decoded_shape"]          = list(decoded.shape)
        diag["chexgen"]["decoded_value_range"]    = [
            float(decoded.min().item()), float(decoded.max().item()),
        ]

        # PIL conversion (RGB; downstream may convert to grayscale for save)
        pil = latent_image_to_pil(decoded)

        # GPU memory snapshot
        if torch.cuda.is_available():
            diag["memory"] = {
                "peak_gb":   round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "active_gb": round(torch.cuda.memory_allocated()    / 1e9, 2),
            }

        return pil, diag


def load_chexgen(device: torch.device, num_steps: int) -> ChexGenWrapper:
    """
    Load DiT + VAE + T5Embedder. Returns a ChexGenWrapper.

    We bypass tools/sample.py and DDP entirely. The radiffuser package is
    imported by adding ChexGen/ to sys.path; module side-effects register
    DiT_XL_2 with mmengine's MODELS Registry.
    """
    logger.info("Loading ChexGen (DiT + VAE + T5)...")
    if CHEXGEN_DIR not in sys.path:
        sys.path.insert(0, CHEXGEN_DIR)

    # Triggers @MODELS.register_module() decorators in dit.py
    from radiffuser.models import dit as _dit_mod  # noqa: F401
    from radiffuser.models.builder import build_model
    from radiffuser.models.t5     import T5Embedder
    from radiffuser.diffusion     import create_diffusion
    from radiffuser.utils         import find_model

    from mmengine import Config as MMConfig
    from diffusers.models import AutoencoderKL

    cfg = MMConfig.fromfile(CHEXGEN_CFG)
    model_cfg   = cfg.get("model")
    latent_size = int(model_cfg.get("input_size"))
    token_num   = int(model_cfg.get("token_num", 120))
    logger.info(f"  cfg.input_size={latent_size}  cfg.token_num={token_num}  "
                f"cfg.type={model_cfg.get('type')}")

    # ── DiT ───────────────────────────────────────────────────────────────────
    dit = build_model(model_cfg).to(device)
    sd  = find_model(CHEXGEN_CKPT, revised_keys={"module.": ""})
    missing, unexpected = dit.load_state_dict(sd, strict=False)
    if missing or unexpected:
        # Most likely culprits: 'pos_embed' or 'y_embedder.y_embedding' are
        # parameters that may or may not be in the released ckpt depending on
        # the training pipeline. They're either deterministic (sin-cos) or
        # frozen at init, so missing is non-fatal IF the checkpoint matches
        # the model architecture otherwise.
        logger.warning(f"  DiT load_state_dict missing keys ({len(missing)}): "
                       f"{missing[:5]}{'...' if len(missing) > 5 else ''}")
        logger.warning(f"  DiT load_state_dict unexpected keys ({len(unexpected)}): "
                       f"{unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")
    dit.float().eval()
    n_params = sum(p.numel() for p in dit.parameters())
    logger.info(f"  ✓ DiT loaded: {n_params/1e6:.0f}M params, FP32, "
                f"GPU mem ~{n_params*4/1e9:.1f} GB")

    # ── VAE ───────────────────────────────────────────────────────────────────
    vae_id = "stabilityai/sd-vae-ft-ema"
    vae = AutoencoderKL.from_pretrained(vae_id).to(device).eval()
    logger.info(f"  ✓ VAE loaded: {vae_id}")

    # ── T5 (BF16, GPU-resident) ───────────────────────────────────────────────
    # T5Embedder hardcodes its default cache to ~/.cache/IF_, which lives in HOME
    # (often a tight quota). It is pointed at T5_CACHE_DIR instead. The path
    # contains the model dir directly, NOT a 't5-v1_1-xxl' subdir — T5Embedder
    # appends that itself when local_cache=True.
    t5_cache_dir = str(repo_config.T5_CACHE_DIR)
    t5 = T5Embedder(device=device, cache_dir=t5_cache_dir)
    logger.info(f"  ✓ T5Embedder loaded: dir_or_name={t5.dir_or_name}  "
                f"dtype={t5.torch_dtype}  device={t5.device}  "
                f"cache_dir={t5_cache_dir}")

    # ── Diffusion (respaced) ──────────────────────────────────────────────────
    diffusion = create_diffusion(str(num_steps))
    logger.info(f"  ✓ Diffusion: num_steps={num_steps}  "
                f"actual_timesteps={diffusion.num_timesteps}")

    return ChexGenWrapper(dit, vae, t5, diffusion, latent_size, token_num, device)


# ══════════════════════════════════════════════════════════════════════════════
#  SELF-TEST
# ══════════════════════════════════════════════════════════════════════════════

def run_self_test(chexgen, medclip, tokenizer, device):
    """
    Generate a known prompt end-to-end and assert all shapes and norms.
    Fails fast if any component is mis-wired.
    """
    logger.info("\n" + "─" * 60)
    logger.info("SELF-TEST: end-to-end smoke test of ChexGen → MedCLIP")
    logger.info("─" * 60)
    test_prompt = ("Lungs are clear. Heart is normal size probably exaggerated "
                   "by mediastinal fat. No pleural abnormality.")
    t0 = time.time()
    pil, diag = chexgen.generate(
        test_prompt, seed=42, num_steps=chexgen.diffusion.num_timesteps,
        cfg_scale=4.0,
    )
    logger.info(f"  ChexGen wallclock={time.time()-t0:.1f}s  "
                f"size={pil.size}  mode={pil.mode}")
    assert pil.size == (512, 512) and pil.mode == "RGB"

    img_e  = embed_image(medclip, pil, device)
    text_e = embed_text(medclip, tokenizer, test_prompt, device)
    assert img_e.shape  == (256,), f"img_embed shape: {img_e.shape}"
    assert text_e.shape == (256,), f"text_embed shape: {text_e.shape}"
    assert abs(img_e.norm().item()  - 1.0) < 0.01
    assert abs(text_e.norm().item() - 1.0) < 0.01

    sim = cosine_sim(img_e, text_e)
    logger.info(f"  ✓ Image embed: shape={tuple(img_e.shape)}  norm={img_e.norm():.4f}")
    logger.info(f"  ✓ Text embed:  shape={tuple(text_e.shape)}  norm={text_e.norm():.4f}")
    logger.info(f"  ✓ img↔text cosine (sanity, expect > 0): {sim:+.4f}")
    logger.info(f"  ✓ Diag: t5_natural={diag['t5']['natural_token_count']}  "
                f"used={diag['t5']['used_token_count']}  "
                f"trunc={diag['t5']['was_truncated']}  "
                f"sample={diag['chexgen']['sampling_wallclock_s']}s  "
                f"vae={diag['chexgen']['vae_decode_wallclock_s']}s  "
                f"range=[{diag['chexgen']['decoded_value_range'][0]:.2f}, "
                f"{diag['chexgen']['decoded_value_range'][1]:.2f}]")
    logger.info("SELF-TEST PASSED")
    logger.info("─" * 60 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
#  ATTRACTOR LOOP (single study)
# ══════════════════════════════════════════════════════════════════════════════

def run_loop(
    *,
    gt_image_path: str,
    study_id: str,
    gt_findings: str,
    medclip,
    tokenizer,
    maira,
    chexgen: ChexGenWrapper,
    device: torch.device,
    n_iters: int,
    output_dir: str,
    num_steps: int,
    cfg_scale: float,
    seed: int,
) -> dict:
    study_dir = os.path.join(output_dir, study_id)
    os.makedirs(study_dir, exist_ok=True)

    # ── GT image + findings ───────────────────────────────────────────────────
    gt_pil = Image.open(gt_image_path).convert("RGB")
    gt_pil_512 = gt_pil.resize((512, 512), Image.LANCZOS)
    gt_pil_512.convert("L").save(os.path.join(study_dir, "gt_image.png"))
    with open(os.path.join(study_dir, "gt_findings.txt"), "w") as f:
        f.write(gt_findings)

    # Anchors
    anchor_img  = embed_image(medclip, gt_pil, device)
    anchor_text = embed_text(medclip, tokenizer, gt_findings, device)
    np.save(os.path.join(study_dir, "anchor_img_embed.npy"),  anchor_img.numpy())
    np.save(os.path.join(study_dir, "anchor_text_embed.npy"), anchor_text.numpy())
    logger.info(f"  [{study_id}] anchors: "
                f"img_norm={anchor_img.norm():.4f}  txt_norm={anchor_text.norm():.4f}  "
                f"gt_pil_orig={gt_pil.size}")

    metrics = {
        "study_id":    study_id,
        "gt_findings": gt_findings,
        "gt_image_path": gt_image_path,
        "config": {
            "n_iters":   n_iters,
            "num_steps": num_steps,
            "cfg_scale": cfg_scale,
            "base_seed": seed,
        },
        "anchor_norms": {
            "img":  float(anchor_img.norm().item()),
            "text": float(anchor_text.norm().item()),
        },
        "iterations": [],   # detailed diagnostics
        # Compact lists for downstream analysis (mirror FLUX.2 metrics format)
        "findings":        [],
        "image_cosine":    [],
        "text_cosine":     [],
        "embed_l2":        [],
        "image_evolution": [],
        "text_evolution":  [],
    }

    current_img    = gt_pil           # iteration 0 input is GT
    prev_img_emb   = None
    prev_text_emb  = None

    for k in range(n_iters + 1):
        iter_seed = seed + k
        iter_diag = {"k": k, "iter_seed": iter_seed,
                     "input_image_source": "ground_truth" if k == 0 else f"gen_iter_{k-1:03d}",
                     "input_image_size":   list(current_img.size)}

        # ── MAIRA-2: image → findings ─────────────────────────────────────────
        t0 = time.time()
        findings_k = run_maira(maira, current_img)
        maira_dt = time.time() - t0
        iter_diag["maira"] = {
            "wallclock_s":  round(maira_dt, 2),
            "input_size":   [518, 518],
            "output_chars": len(findings_k),
            "output_words": len(findings_k.split()),
        }
        logger.info(f"  [{study_id}] iter {k}: MAIRA-2 ({maira_dt:.1f}s)  "
                    f"findings_chars={len(findings_k)}  "
                    f"head=\"{findings_k[:120]}{'...' if len(findings_k) > 120 else ''}\"")

        # ── ChexGen: findings → image ─────────────────────────────────────────
        try:
            gen_pil, gen_diag = chexgen.generate(
                findings_k, seed=iter_seed,
                num_steps=num_steps, cfg_scale=cfg_scale,
            )
        except Exception as e:
            logger.error(f"  [{study_id}] iter {k}: ChexGen FAILED: {e}")
            iter_diag["chexgen_error"] = str(e)
            metrics["iterations"].append(iter_diag)
            raise

        iter_diag.update(gen_diag)  # merge t5/chexgen/memory diagnostics

        # Persist artifacts
        gen_pil.convert("L").save(
            os.path.join(study_dir, f"gen_iter_{k:03d}.png"))
        with open(os.path.join(study_dir, f"findings_iter_{k:03d}.txt"), "w") as f:
            f.write(findings_k)

        # ── MedCLIP embeddings ────────────────────────────────────────────────
        img_ek  = embed_image(medclip, gen_pil, device)
        text_ek = embed_text(medclip, tokenizer, findings_k, device)
        np.save(os.path.join(study_dir, f"img_embed_iter_{k:03d}.npy"),  img_ek.numpy())
        np.save(os.path.join(study_dir, f"text_embed_iter_{k:03d}.npy"), text_ek.numpy())

        iter_diag["medclip"] = {
            "img_embed_norm":  float(img_ek.norm().item()),
            "text_embed_norm": float(text_ek.norm().item()),
            "embed_dim":       int(img_ek.shape[0]),
        }

        # ── Metrics ───────────────────────────────────────────────────────────
        img_cos  = cosine_sim(anchor_img,  img_ek)
        txt_cos  = cosine_sim(anchor_text, text_ek)
        l2_to_gt = float((anchor_img - img_ek).norm().item())
        img_evo  = cosine_sim(prev_img_emb,  img_ek)  if prev_img_emb  is not None else None
        txt_evo  = cosine_sim(prev_text_emb, text_ek) if prev_text_emb is not None else None

        iter_diag["metrics"] = {
            "image_cosine":    img_cos,
            "text_cosine":     txt_cos,
            "embed_l2":        l2_to_gt,
            "image_evolution": img_evo,
            "text_evolution":  txt_evo,
        }

        metrics["iterations"].append(iter_diag)
        metrics["findings"].append(findings_k)
        metrics["image_cosine"].append(img_cos)
        metrics["text_cosine"].append(txt_cos)
        metrics["embed_l2"].append(l2_to_gt)
        if img_evo is not None: metrics["image_evolution"].append(img_evo)
        if txt_evo is not None: metrics["text_evolution"].append(txt_evo)

        logger.info(
            f"  [{study_id}] iter {k}: ChexGen sample={gen_diag['chexgen']['sampling_wallclock_s']}s  "
            f"vae={gen_diag['chexgen']['vae_decode_wallclock_s']}s  "
            f"t5_tok={gen_diag['t5']['used_token_count']}/{gen_diag['t5']['natural_token_count']}"
            f"{' (TRUNC)' if gen_diag['t5']['was_truncated'] else ''}  "
            f"img_cos={img_cos:+.4f}  txt_cos={txt_cos:+.4f}  l2={l2_to_gt:.4f}  "
            f"img_evo={img_evo if img_evo is None else f'{img_evo:+.4f}'}  "
            f"txt_evo={txt_evo if txt_evo is None else f'{txt_evo:+.4f}'}"
        )

        # Roll forward
        current_img   = gen_pil
        prev_img_emb  = img_ek
        prev_text_emb = text_ek

    with open(os.path.join(study_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


# ══════════════════════════════════════════════════════════════════════════════
#  CheXagent-2-3b report model: CHEXAGENT_DIR, CHEXAGENT_PROMPT
# ══════════════════════════════════════════════════════════════════════════════

import hashlib
import re
from glob import glob

CHEXAGENT_DIR  = str(repo_config.CHEXAGENT_DIR)   # env CHEXAGENT_DIR still honoured
CHEXAGENT_PROMPT = "Generate a findings report for this chest X-ray."


# ══════════════════════════════════════════════════════════════════════════════
#  CheXagent-2-3b report model: clean_findings, CheXagentWrapper, load_chexagent
# ══════════════════════════════════════════════════════════════════════════════

_TAG_RE   = re.compile(r"\[[^\]]*\]")   # [Breathing: Lungs] etc.
_STAR_RE  = re.compile(r"\*+")
_WS_RE    = re.compile(r"\s+")


def clean_findings(text: str) -> str:
    """Strip CheXagent's [Section: X] headers + markdown -> plain findings prose."""
    t = _TAG_RE.sub(" ", text or "")
    t = _STAR_RE.sub("", t)
    t = _WS_RE.sub(" ", t).strip()
    return t


# ══════════════════════════════════════════════════════════════════════════════
#  CheXagent wrapper — conforms to MAIRAWrapper.generate_report(image_path).findings
# ══════════════════════════════════════════════════════════════════════════════

class CheXagentWrapper:
    def __init__(self, model, tokenizer, device, strip_tags=True, cpu_offload=False):
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.strip_tags = strip_tags
        self.cpu_offload = cpu_offload

    @torch.no_grad()
    def generate_report(self, image_path, indication=None):
        if self.cpu_offload:
            self.model.to(self.device)
        query = self.tok.from_list_format([{"image": image_path}, {"text": CHEXAGENT_PROMPT}])
        conv = [{"from": "system", "value": "You are a helpful assistant."},
                {"from": "human",  "value": query}]
        ids = self.tok.apply_chat_template(conv, add_generation_prompt=True,
                                           return_tensors="pt").to(self.device)
        out = self.model.generate(ids, max_new_tokens=512, do_sample=False, num_beams=1,
                                  pad_token_id=self.tok.eos_token_id)[0]
        text = self.tok.decode(out[ids.size(1):-1]).strip()
        if self.cpu_offload:
            self.model.to("cpu"); torch.cuda.empty_cache()
        findings = clean_findings(text) if self.strip_tags else text
        findings = findings or "No findings reported."

        class _R: pass
        r = _R(); r.findings = findings
        return r


def load_chexagent(device, cpu_offload=False):
    logger.info(f"Loading CheXagent-2-3b (fp32) from {CHEXAGENT_DIR} ...")
    tok = AutoTokenizer.from_pretrained(CHEXAGENT_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        CHEXAGENT_DIR, trust_remote_code=True, torch_dtype=torch.float32).eval()
    if not cpu_offload:
        model = model.to(device)
    logger.info(f"  ✓ CheXagent ready (fp32, {'CPU-offload' if cpu_offload else 'resident on GPU'})")
    return CheXagentWrapper(model, tok, device, strip_tags=True, cpu_offload=cpu_offload)


# ══════════════════════════════════════════════════════════════════════════════
#  Long-horizon continuation: load_existing_metrics, run_long_loop
# ══════════════════════════════════════════════════════════════════════════════

def load_existing_metrics(sid: str, main_dir: str, K_existing: int):
    """Load the metrics.json from chexgen_main and return its content for
    seeding the long-run metrics dict (we extend its lists from k=K_existing+1
    onward).
    """
    p = os.path.join(main_dir, sid, "metrics.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        m = json.load(f)
    # Sanity check that we have at least K_existing+1 iterations
    if len(m.get("image_cosine", [])) < K_existing + 1:
        logger.warning(f"  [{sid}] metrics.json has only "
                       f"{len(m.get('image_cosine', []))} iters; expected "
                       f">= {K_existing + 1}")
        return None
    return m


# ══════════════════════════════════════════════════════════════════════════════
#  Long-horizon continuation loop
# ══════════════════════════════════════════════════════════════════════════════

def run_long_loop(
    *,
    sid: str,
    out_dir: str,
    main_dir: str,
    K_existing: int,
    K_target: int,
    medclip, tokenizer, maira, chexgen, device,
    num_steps: int, cfg_scale: float, base_seed: int,
):
    """Continue the per-study loop from iter K_existing+1 to K_target (inclusive).

    Reads iter-K_existing image and embeddings from out_dir (copied from
    main_dir), runs the standard MAIRA→ChexGen→MedCLIP step for each new k,
    and writes the same artifact set as run_loop.

    Updates metrics.json in-place at the end.
    """
    study_dir = os.path.join(out_dir, sid)
    if not os.path.isdir(study_dir):
        raise FileNotFoundError(f"Expected study dir at {study_dir}")

    # ── Load existing state ───────────────────────────────────────────────────
    metrics = load_existing_metrics(sid, main_dir, K_existing)
    if metrics is None:
        raise RuntimeError(f"[{sid}] no existing metrics.json to extend")

    # Update config to reflect the long run target
    metrics["config"]["n_iters"] = K_target
    metrics["config"]["base_seed_long"] = base_seed
    metrics["config"]["resumed_from_k"] = K_existing

    # Anchors (loaded from disk to avoid re-encoding GT)
    anchor_img  = torch.from_numpy(np.load(os.path.join(study_dir, "anchor_img_embed.npy")))
    anchor_text = torch.from_numpy(np.load(os.path.join(study_dir, "anchor_text_embed.npy")))

    # Iter-K_existing state — initialize "previous" embeddings and "current" image
    last_iter_img_path  = os.path.join(study_dir, f"gen_iter_{K_existing:03d}.png")
    last_iter_findings  = os.path.join(study_dir, f"findings_iter_{K_existing:03d}.txt")
    last_iter_img_emb   = os.path.join(study_dir, f"img_embed_iter_{K_existing:03d}.npy")
    last_iter_text_emb  = os.path.join(study_dir, f"text_embed_iter_{K_existing:03d}.npy")

    current_img   = Image.open(last_iter_img_path).convert("RGB")
    prev_img_emb  = torch.from_numpy(np.load(last_iter_img_emb))
    prev_text_emb = torch.from_numpy(np.load(last_iter_text_emb))

    logger.info(f"  [{sid}] resuming from iter {K_existing}: "
                f"gen_pil_size={current_img.size}  "
                f"prev_img_emb_norm={prev_img_emb.norm():.4f}  "
                f"prev_text_emb_norm={prev_text_emb.norm():.4f}")

    # ── Continuation loop iter K_existing+1 .. K_target ───────────────────────
    for k in range(K_existing + 1, K_target + 1):
        # Resume detection: if iter-k embeddings already exist, skip
        if (os.path.exists(os.path.join(study_dir, f"img_embed_iter_{k:03d}.npy")) and
            os.path.exists(os.path.join(study_dir, f"text_embed_iter_{k:03d}.npy")) and
            os.path.exists(os.path.join(study_dir, f"gen_iter_{k:03d}.png"))):
            # Load saved state and extend metrics (in case metrics.json was lost mid-run)
            with open(os.path.join(study_dir, f"findings_iter_{k:03d}.txt")) as f:
                findings_k = f.read()
            img_ek  = torch.from_numpy(np.load(os.path.join(study_dir, f"img_embed_iter_{k:03d}.npy")))
            text_ek = torch.from_numpy(np.load(os.path.join(study_dir, f"text_embed_iter_{k:03d}.npy")))
            current_img = Image.open(os.path.join(study_dir, f"gen_iter_{k:03d}.png")).convert("RGB")
            # If metrics already has this iter, don't re-append
            if len(metrics["image_cosine"]) > k:
                pass
            else:
                metrics["image_cosine"].append(cosine_sim(anchor_img, img_ek))
                metrics["text_cosine"].append(cosine_sim(anchor_text, text_ek))
                metrics["embed_l2"].append(float((anchor_img - img_ek).norm().item()))
                if prev_img_emb is not None:
                    metrics["image_evolution"].append(cosine_sim(prev_img_emb, img_ek))
                if prev_text_emb is not None:
                    metrics["text_evolution"].append(cosine_sim(prev_text_emb, text_ek))
                metrics["findings"].append(findings_k)
            prev_img_emb, prev_text_emb = img_ek, text_ek
            logger.info(f"  [{sid}] iter {k}: already done, skipping")
            continue

        iter_seed = base_seed + k
        iter_diag = {"k": k, "iter_seed": iter_seed,
                     "input_image_source": f"gen_iter_{k-1:03d}",
                     "input_image_size":   list(current_img.size)}

        # MAIRA
        t0 = time.time()
        findings_k = run_maira(maira, current_img)
        maira_dt = time.time() - t0
        iter_diag["maira"] = {"wallclock_s": round(maira_dt, 2),
                               "input_size":  [518, 518],
                               "output_chars": len(findings_k),
                               "output_words": len(findings_k.split())}
        logger.info(f"  [{sid}] iter {k}: MAIRA-2 ({maira_dt:.1f}s)  "
                    f"chars={len(findings_k)}  "
                    f"head=\"{findings_k[:80]}{'...' if len(findings_k) > 80 else ''}\"")

        # ChexGen
        try:
            gen_pil, gen_diag = chexgen.generate(
                findings_k, seed=iter_seed,
                num_steps=num_steps, cfg_scale=cfg_scale,
            )
        except Exception as e:
            logger.error(f"  [{sid}] iter {k}: ChexGen FAILED: {e}")
            iter_diag["chexgen_error"] = str(e)
            metrics["iterations"].append(iter_diag)
            raise
        iter_diag.update(gen_diag)

        # Persist
        gen_pil.convert("L").save(os.path.join(study_dir, f"gen_iter_{k:03d}.png"))
        with open(os.path.join(study_dir, f"findings_iter_{k:03d}.txt"), "w") as f:
            f.write(findings_k)

        # MedCLIP
        img_ek  = embed_image(medclip, gen_pil, device)
        text_ek = embed_text(medclip, tokenizer, findings_k, device)
        np.save(os.path.join(study_dir, f"img_embed_iter_{k:03d}.npy"),  img_ek.numpy())
        np.save(os.path.join(study_dir, f"text_embed_iter_{k:03d}.npy"), text_ek.numpy())

        iter_diag["medclip"] = {
            "img_embed_norm":  float(img_ek.norm().item()),
            "text_embed_norm": float(text_ek.norm().item()),
            "embed_dim":       int(img_ek.shape[0]),
        }

        # Metrics
        img_cos = cosine_sim(anchor_img, img_ek)
        txt_cos = cosine_sim(anchor_text, text_ek)
        l2_to_gt = float((anchor_img - img_ek).norm().item())
        img_evo = cosine_sim(prev_img_emb,  img_ek)
        txt_evo = cosine_sim(prev_text_emb, text_ek)
        iter_diag["metrics"] = {"image_cosine": img_cos, "text_cosine": txt_cos,
                                 "embed_l2": l2_to_gt,
                                 "image_evolution": img_evo,
                                 "text_evolution":  txt_evo}

        metrics["iterations"].append(iter_diag)
        metrics["findings"].append(findings_k)
        metrics["image_cosine"].append(img_cos)
        metrics["text_cosine"].append(txt_cos)
        metrics["embed_l2"].append(l2_to_gt)
        metrics["image_evolution"].append(img_evo)
        metrics["text_evolution"].append(txt_evo)

        logger.info(
            f"  [{sid}] iter {k}: ChexGen={gen_diag['chexgen']['sampling_wallclock_s']}s  "
            f"vae={gen_diag['chexgen']['vae_decode_wallclock_s']}s  "
            f"t5_tok={gen_diag['t5']['used_token_count']}/{gen_diag['t5']['natural_token_count']}"
            f"{' (TRUNC)' if gen_diag['t5']['was_truncated'] else ''}  "
            f"img_cos={img_cos:+.4f}  txt_cos={txt_cos:+.4f}  l2={l2_to_gt:.4f}  "
            f"img_evo={img_evo:+.4f}  txt_evo={txt_evo:+.4f}"
        )

        # Roll forward
        current_img   = gen_pil
        prev_img_emb  = img_ek
        prev_text_emb = text_ek

        # Snapshot metrics every 10 iters in case the job times out
        if k % 10 == 0:
            with open(os.path.join(study_dir, "metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)

    # Final write
    with open(os.path.join(study_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
#  Run summaries: build_long_summary, build_lyap_sentinel
# ══════════════════════════════════════════════════════════════════════════════

def build_long_summary(long_dir, K=100):
    expected = K + 1  # iter 0 .. iter K inclusive
    sids = sorted(d for d in os.listdir(long_dir)
                  if os.path.isdir(os.path.join(long_dir, d)) and d.isdigit())
    print(f"[chexgen_long] Found {len(sids)} candidate study dirs in {long_dir}")

    finished, skipped = [], []
    for sid in sids:
        sd = os.path.join(long_dir, sid)
        n_img = len(glob(os.path.join(sd, "img_embed_iter_*.npy")))
        n_txt = len(glob(os.path.join(sd, "text_embed_iter_*.npy")))
        n_fnd = len(glob(os.path.join(sd, "findings_iter_*.txt")))
        m_path = os.path.join(sd, "metrics.json")
        ok = (n_img == expected and n_txt == expected and n_fnd == expected
              and os.path.exists(m_path))
        if not ok:
            skipped.append((sid, n_img, n_txt, n_fnd, os.path.exists(m_path)))
            continue
        try:
            with open(m_path) as f:
                finished.append(json.load(f))
        except Exception as e:
            skipped.append((sid, n_img, n_txt, n_fnd, f"json_error:{e}"))

    summary = {"n_studies": len(finished), "per_study": finished}
    out_path = os.path.join(long_dir, "summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f)
    print(f"[chexgen_long] Wrote {out_path} with {len(finished)} fully-finished studies "
          f"(skipped {len(skipped)}).")
    if skipped:
        print(f"[chexgen_long] First {min(5, len(skipped))} skipped:")
        for row in skipped[:5]:
            print(f"    sid={row[0]} img={row[1]} txt={row[2]} fnd={row[3]} metrics={row[4]}")


def build_lyap_sentinel(lyap_dir):
    if not os.path.isdir(lyap_dir):
        print(f"[lyapunov]   WARNING: dir not found: {lyap_dir}")
        return
    out_path = os.path.join(lyap_dir, "summary.json")
    with open(out_path, "w") as f:
        json.dump({"note": "sentinel — attractor_analysis.py walks anchor_*/seed_* at runtime"}, f)
    n_anchors = len(glob(os.path.join(lyap_dir, "anchor_*")))
    print(f"[lyapunov]   Wrote sentinel {out_path}  (found {n_anchors} anchor_* dirs)")


# ══════════════════════════════════════════════════════════════════════════════
#  Sweep summaries: per-condition sweep summary (the condition list is read from the sub-folders)
# ══════════════════════════════════════════════════════════════════════════════

def write_sweep_summary(root):
    """Write root/sweep_summary.json from root/cfg_X.X/<sid>/metrics.json or root/steps_NNN/<sid>/...
    (keys: per_trajectory + per_cfg / per_steps)."""
    conds = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))
                   and (d.startswith("cfg_") or d.startswith("steps_")))
    assert conds and len({c.split("_")[0] for c in conds}) == 1, f"mixed or no conditions in {root}: {conds}"
    kind = conds[0].split("_")[0]
    all_results = []
    for c in conds:
        val = float(c[4:]) if kind == "cfg" else int(c[6:])
        for sid in sorted(s for s in os.listdir(os.path.join(root, c)) if s.isdigit()):
            mp = os.path.join(root, c, sid, "metrics.json")
            if os.path.exists(mp):
                with open(mp) as f:
                    m = json.load(f)
                all_results.append({("cfg" if kind == "cfg" else "num_steps"): val, "anchor": sid, **m})
    values = sorted({r["cfg" if kind == "cfg" else "num_steps"] for r in all_results})
    key = "per_cfg" if kind == "cfg" else "per_steps"
    sweep_summary = {"per_trajectory": all_results, key: {}}
    K_total = max(len(r.get("image_cosine", [])) for r in all_results)
    for v in values:
        if kind == "cfg":
            cell = [r for r in all_results if abs(r["cfg"] - v) < 1e-6]
        else:
            cell = [r for r in all_results if r["num_steps"] == v]
        if not cell:
            continue
        stats = {"n_trajectories": len(cell)}
        for k in range(K_total):
            ic = [r["image_cosine"][k] for r in cell
                  if len(r.get("image_cosine", [])) > k]
            tc = [r["text_cosine"][k]  for r in cell
                  if len(r.get("text_cosine",  [])) > k]
            if ic:
                stats[f"iter_{k}"] = {
                    "image_cos_mean": float(np.mean(ic)),
                    "image_cos_std":  float(np.std(ic)),
                    "text_cos_mean":  float(np.mean(tc)),
                    "text_cos_std":   float(np.std(tc)),
                }
        sweep_summary[key][f"{v:.1f}" if kind == "cfg" else f"{v:03d}"] = stats
    out_path = os.path.join(root, "sweep_summary.json")
    with open(out_path, "w") as f:
        json.dump(sweep_summary, f, indent=2, default=str)
    logger.info(f"Wrote sweep summary → {out_path} ({len(all_results)} trajectories, {key})")


# ══════════════════════════════════════════════════════════════════════════════
#  Seeding, study selection, resume, command line
# ══════════════════════════════════════════════════════════════════════════════

class IsolatedRNGChexGen:
    """--isolated_rng (opt-in): reseed torch's CPU and CUDA generators from the iteration seed before every
    ChexGen sampling call. ChexGenWrapper.generate seeds only the initial latent; the reverse-diffusion steps
    draw from the process-global CUDA generator (radiffuser p_sample: th.randn_like), so without this flag a
    trajectory also depends on everything sampled earlier in the same process. With it, each generated image
    depends only on its findings text and seed. The runs of the paper use the default (off): docs/RUN_NOTES.md."""

    def __init__(self, inner):
        self._inner = inner

    def generate(self, findings_text, *, seed, num_steps, cfg_scale):
        torch.manual_seed(seed)                     # CPU + every CUDA device
        gen_pil, gen_diag = self._inner.generate(findings_text, seed=seed, num_steps=num_steps, cfg_scale=cfg_scale)
        gen_diag.setdefault("chexgen", {})["isolated_rng"] = True
        return gen_pil, gen_diag

    def __getattr__(self, name):
        return getattr(self._inner, name)


def study_seed(sid: str, replicate: int = 0, base_seed: int = 42) -> int:
    """The per-study seeding scheme: (42 + int(sha256(key)[:8], 16)) & 0x7FFFFFFF."""
    key = str(sid) if replicate == 0 else f"{sid}/rep{replicate}"
    return (base_seed + int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)) & 0x7FFFFFFF


def load_test_studies(data_csv):
    """Test split, has_findings, one row (first image) per study."""
    df = pd.read_csv(data_csv, low_memory=False)
    df = df[df["split"] == "test"]
    if "has_findings" in df.columns:
        mask = df["has_findings"].astype(str).str.lower().isin(["true", "1", "1.0"])
        df = df[mask]
    df = df.groupby("study_id", as_index=False).first()
    df["study_id"] = df["study_id"].astype(str)
    return df.sort_values("study_id").reset_index(drop=True)


def resolve_studies(spec, df):
    """--studies: 'all' | a .csv (column study_id) or .txt (one id per line) | ids (space/comma separated)."""
    if len(spec) == 1 and spec[0] == "all":
        return list(df["study_id"])
    if len(spec) == 1 and os.path.isfile(spec[0]):
        p = spec[0]
        if p.endswith(".csv"):
            ids = [str(s) for s in pd.read_csv(p, dtype=str)["study_id"]]
        else:
            ids = [l.split()[0] for l in open(p) if l.strip() and not l.startswith("#")]
    else:
        ids = [s for item in spec for s in item.split(",") if s]
    known = set(df["study_id"])
    missing = [s for s in ids if s not in known]
    if missing:
        logger.warning(f"{len(missing)} requested studies not in the test split with findings: {missing[:5]}")
    return [s for s in ids if s in known]


def last_complete_iter(study_dir):
    """Largest k such that every iteration 0..k has all four per-iteration files (-1 if none)."""
    k = -1
    while all(os.path.exists(os.path.join(study_dir, t.format(k + 1))) for t in
              ("gen_iter_{:03d}.png", "findings_iter_{:03d}.txt",
               "img_embed_iter_{:03d}.npy", "text_embed_iter_{:03d}.npy")):
        k += 1
    return k


def rebuild_metrics_from_disk(study_id, study_dir, K_have, seed, num_steps, cfg_scale, gt_image_path,
                              out_path=None):
    """metrics.json for iterations 0..K_have from the saved files, when the run died before writing it.
    Lists use the same definitions as run_loop; per-iteration diagnostics that were not saved are absent.
    Written to out_path (default: <study_dir>/metrics.json); out_path lets a finished run folder stay untouched."""
    anchor_img  = torch.from_numpy(np.load(os.path.join(study_dir, "anchor_img_embed.npy")))
    anchor_text = torch.from_numpy(np.load(os.path.join(study_dir, "anchor_text_embed.npy")))
    with open(os.path.join(study_dir, "gt_findings.txt")) as f:
        gt_findings = f.read()
    m = {"study_id": study_id, "gt_findings": gt_findings, "gt_image_path": gt_image_path,
         "config": {"n_iters": K_have, "num_steps": num_steps, "cfg_scale": cfg_scale, "base_seed": seed,
                    "rebuilt_from_disk_upto_k": K_have},
         "anchor_norms": {"img": float(anchor_img.norm().item()), "text": float(anchor_text.norm().item())},
         "iterations": [], "findings": [], "image_cosine": [], "text_cosine": [], "embed_l2": [],
         "image_evolution": [], "text_evolution": []}
    prev_i = prev_t = None
    for k in range(K_have + 1):
        with open(os.path.join(study_dir, f"findings_iter_{k:03d}.txt")) as f:
            fk = f.read()
        ie = torch.from_numpy(np.load(os.path.join(study_dir, f"img_embed_iter_{k:03d}.npy")))
        te = torch.from_numpy(np.load(os.path.join(study_dir, f"text_embed_iter_{k:03d}.npy")))
        ic, tc = cosine_sim(anchor_img, ie), cosine_sim(anchor_text, te)
        l2 = float((anchor_img - ie).norm().item())
        ie_evo = cosine_sim(prev_i, ie) if prev_i is not None else None
        te_evo = cosine_sim(prev_t, te) if prev_t is not None else None
        m["iterations"].append({"k": k, "iter_seed": seed + k, "rebuilt_from_disk": True,
                                "input_image_source": "ground_truth" if k == 0 else f"gen_iter_{k-1:03d}",
                                "metrics": {"image_cosine": ic, "text_cosine": tc, "embed_l2": l2,
                                            "image_evolution": ie_evo, "text_evolution": te_evo}})
        m["findings"].append(fk); m["image_cosine"].append(ic); m["text_cosine"].append(tc)
        m["embed_l2"].append(l2)
        if ie_evo is not None: m["image_evolution"].append(ie_evo)
        if te_evo is not None: m["text_evolution"].append(te_evo)
        prev_i, prev_t = ie, te
    with open(out_path or os.path.join(study_dir, "metrics.json"), "w") as f:
        json.dump(m, f, indent=2)
    return m


def resume_trajectory(*, study_id, out_dir, K, seed, gt_image_path, medclip, tokenizer, report_model,
                      chexgen, device, num_steps, cfg_scale):
    """Continue study_id from its last complete iteration with run_long_loop (input = that iteration's
    generated image, seeds = seed + k). Never restarts from an earlier image."""
    sd = os.path.join(out_dir, study_id)
    K_have = last_complete_iter(sd)
    mp = os.path.join(sd, "metrics.json")
    m = None
    if os.path.exists(mp):
        with open(mp) as f:
            m = json.load(f)
    n_m = len(m.get("image_cosine", [])) if m else 0
    if not m or n_m == 0 or n_m - 1 > K_have:
        logger.info(f"  [{study_id}] rebuilding metrics.json from disk for k = 0..{K_have}")
        m = rebuild_metrics_from_disk(study_id, sd, K_have, seed, num_steps, cfg_scale, gt_image_path)
        n_m = K_have + 1
    K_existing = n_m - 1   # iterations K_existing+1..K_have are on disk and re-read by run_long_loop
    logger.info(f"  [{study_id}] resume: files complete to k={K_have}, metrics to k={K_existing}; "
                f"continuing to K={K} with seed {seed} + k")
    return run_long_loop(sid=study_id, out_dir=out_dir, main_dir=out_dir, K_existing=K_existing,
                         K_target=K, medclip=medclip, tokenizer=tokenizer, maira=report_model,
                         chexgen=chexgen, device=device, num_steps=num_steps, cfg_scale=cfg_scale,
                         base_seed=seed)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--studies", nargs="+", default=["all"],
                   help="'all' test studies, a .csv (study_id column) / .txt file, or study ids")
    p.add_argument("--K", type=int, default=100, help="last iteration (k = 0..K)")
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--resume", action="store_true",
                   help="continue partial trajectories from their last complete iteration")
    p.add_argument("--report_model", choices=["maira2", "chexagent"], default="maira2")
    p.add_argument("--cfg_scale", type=float, default=4.0)
    p.add_argument("--steps", type=int, default=100, help="ChexGen sampling steps")
    p.add_argument("--noise_replicates", type=int, default=0,
                   help="N > 0: N seed replicates per study under anchor_<sid>/seed_NN (Lyapunov)")
    p.add_argument("--base_seed", type=int, default=42)
    p.add_argument("--data_csv", type=str, default=DATA_CSV)
    p.add_argument("--chunk_idx", type=int, default=0, help="SLURM array index")
    p.add_argument("--n_chunks", type=int, default=1)
    p.add_argument("--cpu_offload", action="store_true", help="CheXagent: keep weights on CPU between calls")
    p.add_argument("--skip_self_test", action="store_true")
    p.add_argument("--isolated_rng", action="store_true",
                   help="reseed the torch generators from the iteration seed before each ChexGen call, so a "
                        "trajectory is reproducible from its seed alone (default off, as in the runs of the paper)")
    p.add_argument("--sweep_summary", type=str, default=None,
                   help="only aggregate DIR/{cfg_*,steps_*}/ into DIR/sweep_summary.json and exit")
    a = p.parse_args()
    if a.sweep_summary is None and a.out_dir is None:
        p.error("--out_dir is required")
    return a


def main():
    args = parse_args()
    if args.sweep_summary:
        write_sweep_summary(args.sweep_summary)
        return
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("=" * 60)
    logger.info("run_loop")
    logger.info("=" * 60)
    for k, v in vars(args).items():
        logger.info(f"  {k}: {v}")
    if torch.cuda.is_available():
        gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"  GPU: {torch.cuda.get_device_name(0)} ({gb:.0f} GB)")
        torch.cuda.reset_peak_memory_stats()

    df = load_test_studies(args.data_csv)
    studies = resolve_studies(args.studies, df)
    n = len(studies)
    csz = (n + args.n_chunks - 1) // args.n_chunks
    studies = studies[args.chunk_idx * csz: min((args.chunk_idx + 1) * csz, n)]
    rows = df.set_index("study_id")
    reps = list(range(args.noise_replicates)) if args.noise_replicates > 0 else [0]
    units = [(sid, r, (f"anchor_{sid}/seed_{r:02d}" if args.noise_replicates > 0 else sid))
             for sid in studies for r in reps]
    logger.info(f"  {n} studies selected; chunk {args.chunk_idx + 1}/{args.n_chunks} -> "
                f"{len(studies)} studies, {len(units)} trajectories")

    todo = []
    for sid, r, path in units:
        sd = os.path.join(args.out_dir, path)
        K_have = last_complete_iter(sd) if os.path.isdir(sd) else -1
        mp = os.path.join(sd, "metrics.json")
        complete = K_have >= args.K and os.path.exists(mp) and \
            len(json.load(open(mp)).get("image_cosine", [])) >= args.K + 1
        if complete:
            continue
        if K_have >= 0 and not args.resume:
            logger.warning(f"  [{path}] partial trajectory (k <= {K_have}); skipped — use --resume")
            continue
        todo.append((sid, r, path, K_have))
    logger.info(f"  {len(todo)} trajectories to run ({len(units) - len(todo)} complete or skipped)")

    if todo:
        logger.info("\nLoading models...")
        medclip, _, tokenizer = load_medclip(device)
        report_model = (load_maira() if args.report_model == "maira2"
                        else load_chexagent(device, cpu_offload=args.cpu_offload))
        chexgen = load_chexgen(device, num_steps=args.steps)
        if args.isolated_rng:
            chexgen = IsolatedRNGChexGen(chexgen)
        if not args.skip_self_test:
            run_self_test(chexgen, medclip, tokenizer, device)

    failed = []
    for i, (sid, r, path, K_have) in enumerate(todo):
        row = rows.loc[sid]
        img_path = row["image_path"]
        gt_findings = str(row["findings"]) if pd.notna(row.get("findings")) else ""
        seed = study_seed(sid, r, args.base_seed)
        logger.info(f"\n{'─'*60}\n[{i+1}/{len(todo)}] {path}  seed={seed}  "
                    f"{'resume from k=' + str(K_have) if K_have >= 0 else 'from ground truth'}")
        if not gt_findings or not os.path.exists(img_path):
            logger.warning(f"  [{path}] empty findings or missing image; skipped")
            continue
        try:
            if K_have >= 0:
                resume_trajectory(study_id=path, out_dir=args.out_dir, K=args.K, seed=seed,
                                  gt_image_path=img_path, medclip=medclip, tokenizer=tokenizer,
                                  report_model=report_model, chexgen=chexgen, device=device,
                                  num_steps=args.steps, cfg_scale=args.cfg_scale)
            else:
                run_loop(gt_image_path=img_path, study_id=path, gt_findings=gt_findings,
                         medclip=medclip, tokenizer=tokenizer, maira=report_model, chexgen=chexgen,
                         device=device, n_iters=args.K, output_dir=args.out_dir,
                         num_steps=args.steps, cfg_scale=args.cfg_scale, seed=seed)
        except Exception as e:
            logger.error(f"  [{path}] FAILED: {e}")
            traceback.print_exc()
            failed.append(path)
            gc.collect()
            torch.cuda.empty_cache()

    logger.info(f"\nCOMPLETE: {len(todo) - len(failed)} run, {len(failed)} failed {failed[:10]}")
    if args.noise_replicates > 0:
        build_lyap_sentinel(args.out_dir)
    else:
        build_long_summary(args.out_dir, K=args.K)


if __name__ == "__main__":
    main()
