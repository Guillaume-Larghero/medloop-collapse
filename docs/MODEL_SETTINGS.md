# Model settings

Values are read from the code in this repository and from the logs of the runs that produced the released
results.

## 1. Observer: MedCLIP-XR-512 (`observer/CLIP/`, trained with `observer/train.py`)

Sources: `observer/CLIP/config/config.py` (dataclass defaults), `observer/CLIP/outputs/config.json` (the
configuration saved by the training run; identical to the defaults for every hyperparameter),
`observer/CLIP/training/trainer.py`, `observer/CLIP/model/clip_model.py`, `observer/CLIP/loss/losses.py`,
and the training log.

**Architecture.**
- Image encoder: `timm vit_base_patch16_224`, ImageNet-pretrained, run at 512×512 (positional embeddings
  interpolated 14×14 → 32×32). Attention pooling (hidden ratio 0.25, spatial reduction 8), feature dim 768.
- Text encoder: `emilyalsentzer/Bio_ClinicalBERT`, max length 512 tokens, top 4 layers used
  (`TEXT_NUM_LAYERS = 4`), feature dim 768.
- Projection heads: 2 layers, hidden 512, dropout 0.2, output **256-d, L2-normalised**.
- Auxiliary CheXpert head: 14 labels, hidden ratio 0.5.

**Data.**
- MIMIC-CXR FINDINGS only (`USE_FINDINGS_ONLY = True`). Rows without FINDINGS are dropped; empty text
  becomes "No findings reported.".
- Splits: train 55,246 images, validate 445, test 1,081. The test split is the 1,081-study loop cohort.
- Image size 512; ImageNet mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225).
- Training augmentation:
  - random resized crop, scale [0.7, 1.0], ratio 1.0;
  - rotation ±5°;
  - colour jitter, brightness 0.2 and contrast 0.2;
  - random erasing, p = 0.2 (scale 0.02–0.1, ratio 0.3–3.3).
- Inference transform (loop and reference corpus): `Resize((512, 512), LANCZOS)` + ImageNet normalisation
  (`MEDCLIP_TRANSFORM` in `loop/run_loop.py`, `observer/embed.py`).

**Optimisation.**

| setting | value |
|---|---|
| epochs scheduled | 100 (`NUM_EPOCHS`) |
| epochs run | **87 complete**; the job was cancelled during epoch 88 |
| batch size | 8 per step, gradient accumulation 16 → effective batch **128** |
| optimizer | **AdamW**, weight decay 1e-4, gradient clipping 1.0, AMP (fp16 autocast) |
| learning rates (parameter groups) | image encoder 5e-6, text encoder 5e-6, projection heads 1e-4, `logit_scale` 1e-4, CheXpert head 1e-4 (`clip_model.get_param_groups`). The global `LEARNING_RATE = 1e-4` is not used by the groups |
| schedule | linear warm-up from 0.01× to 1× over 10 epochs (4,310 optimizer steps), then cosine annealing to 1e-6 over the remaining steps; 431 optimizer steps/epoch, 43,100 total |
| loss | 0.99 × InfoNCE averaged over image→text and text→image (hard-negative weighting, ratio 0.25) + 0.01 × CheXpert focal BCE (γ = 2.0), label smoothing 0 |
| temperature | **constant τ = 0.07**: `CLIPLoss` divides logits by `config.training.TEMPERATURE`. The model also defines a learnable `logit_scale`, initialised to log(1/0.07) and placed in the optimizer, but the loss never uses it, so it has no effect on training |
| seed / determinism | seed 42 (Python, NumPy, torch, CUDA); `cudnn.deterministic = True`, `benchmark = False` |
| validation | every 3 epochs, on the 445-image validate split |
| checkpoint selection | `best_model.pth` = lowest validation loss. Seven improvements were logged; the last is at **epoch 27, val_loss 0.7489**. Periodic checkpoints were saved every 10 epochs. The loop, the reference corpus and all analyses use `best_model.pth` (`config.MEDCLIP_CKPT`) |

Environment: `medclip_env` (torch 2.6.0+cu124, transformers 5.4.0; `env/`). Launcher: `slurm/train_observer.sh`
(1 GPU, 8 CPU, 60 GB, 3.5 days).

## 2. Main loop: MAIRA-2 ↔ ChexGen (`loop/run_loop.py`)

| component | setting |
|---|---|
| report model | `microsoft/maira-2`, revision `795a2b1cd4a310624b4e3d14b5a23e41fd273deb`, float16. `generate(max_new_tokens=300, use_cache=True)` with no `do_sample`: greedy unless the model's generation config enables sampling (`load_maira`) |
| image generator | ChexGen (`finetune_impression_512.pth`; the ChexGen repository is required on `CHEXGEN_DIR`), `num_steps = 100`, `cfg_scale = 4.0`, VAE `stabilityai/sd-vae-ft-ema` revision `f04b2c4b98319346dad8c65879f680b1997b204a`, T5 encoder `t5-v1_1-xxl` (`T5_CACHE_DIR`). The seeds are described in `docs/RUN_NOTES.md` |

## 3. Second model pair: CheXagent-2-3b ↔ ChexGen (`loop/run_loop.py --report_model chexagent`)

| setting | value |
|---|---|
| model | `StanfordAIMI/CheXagent-2-3b` (local snapshot in `CHEXAGENT_DIR`; architecture `CheXagentForCausalLM`, `model_type = phi`, `transformers_version = 4.40.0`). The snapshot's revision hash was not recorded |
| loading | `AutoTokenizer` + `AutoModelForCausalLM`, `trust_remote_code=True`, **float32** (bf16 weights fail in the SigLIP vision path) (`load_chexagent`) |
| prompt | system `"You are a helpful assistant."`; user: image + `"Generate a findings report for this chest X-ray."`, built with `tokenizer.from_list_format([{image}, {text}])` and `apply_chat_template(add_generation_prompt=True)` |
| decoding | **greedy**: `max_new_tokens=512, do_sample=False, num_beams=1, pad_token_id=eos`; output decoded without the final token (`CheXagentWrapper`) |
| post-processing | `clean_findings`: remove `[Section: X]` tags and `*` markdown, collapse whitespace; empty output → `"No findings reported."` |
| image generator | ChexGen, `num_steps = 100`, `cfg_scale = 4.0` (as in the main run); per-study seed `SHA(sid)`, `+ k` per iteration |
| cohort | 100 test-split anchors (`docs/ids/chexagent_anchors.txt`), generated to k = 50, then continued to K = 100 |
| observer | MedCLIP-XR-512 |
| environment | `chexagent_env` (transformers 4.40.0, torch 2.5.1) |

## 4. Alternative observer: BiomedCLIP (`observer/embed.py --mode run --model biomedclip`)

| setting | value |
|---|---|
| checkpoint | `hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`, revision **`9f341de24bfb00180f1b847274256e9b65a3a32e`**, loaded with `open_clip.create_model_from_pretrained` and `open_clip.get_tokenizer` (`OpenCLIPEncoder`) |
| architecture | image tower `timm vit_base_patch16_224` at 224 px; text tower `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`, context length 256; joint embedding **512-d** |
| image preprocessing | the `preprocess` returned by `create_model_from_pretrained` (open_clip's evaluation transform: resize + centre crop to 224, RGB, to-tensor, normalise), mean (0.48145466, 0.4578275, 0.40821073), std (0.26862954, 0.26130258, 0.27577711); images converted to RGB first |
| text preprocessing | `tokenizer(texts, context_length=256)`, no other cleaning; findings read from `findings_iter_k.txt` / `gt_findings.txt` |
| outputs | `encode_image` / `encode_text`, L2-normalised, saved as float32 `.npy` per iteration in the same layout as the MedCLIP embeddings |
| run | `slurm/embed_biomedclip.sh` (`--batch_size 64`), input: the main run (1,081 studies) |
| environment | the open_clip version of the environment that ran the job was not recorded; `loop_env` has open_clip_torch 3.2.0 |
