# Information collapse in coupled medical generative loops

[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Larghero G^, Kenia R^, Su FY, Chang DR, Kao TW, Tsai MH, Wang FY, Cheng TF, Lotter W, Yu KH+.

*^These authors contributed equally to this manuscript. +Correspondence to Kun-Hsing Yu.*

*Lead Contact: Kun-Hsing Yu, M.D., Ph.D.*

#### ABSTRACT

Iteratively coupled generative models have been shown to produce outputs that collapse onto generic motifs, irrespective of the initial input. Understanding whether the same failure arises in medical AI is critical, as increasingly complex AI frameworks use generated outputs to drive patient care, and current standard benchmarks are not equipped to detect such compounded failure modes if they exist. Here, we investigate repeated image–report generation in chest radiography by coupling a radiology report generator with a text-conditioned image generator. Using a dynamical-systems framework, we quantify how patient-specific information decays and characterize the recurring outputs that emerge. Our framework reveals that patient-specific information is rapidly lost, with the signal identifying the source study halving within three generation rounds and falling to near-chance levels by approximately thirty rounds. Blinded clinicians likewise perform at chance when matching late-stage generated reports to their source radiographs. Unrelated patient studies converge on the same few reports, dominated by disease labels invisible to the benchmark used to evaluate each model individually. Through the lens of dynamical-systems analysis, the loop settles into a bounded stochastic attractor. The loss of source information persists when the report generator or the observer is replaced, and the same pattern of loss and concentration appears in a natural-image loop. As iterated coupled inference becomes more prevalent in clinical and synthetic-data pipelines, evaluation across iterations, not just single-step accuracy, is a prerequisite for deploying these systems responsibly.

![Overview of the coupled report and image generation loop and a representative trajectory](docs/fig1.png)

## Installation

The code was run on Linux with NVIDIA A100 GPUs and SLURM. Three conda environments are used (`env/`):
- `loop_env`: loop, analyses, figures, tables.
- `chexagent_env`: the CheXagent-2-3b loop.
- `medclip_env`: observer training.

From the repository root:

```bash
conda env create -p $LOOP_SCRATCH/conda_envs/chexagent_env -f env/environment-chexagent_env.yml
conda env create -p $LOOP_SCRATCH/conda_envs/medclip_env   -f env/environment-medclip_env.yml
# loop_env pins a development build of diffusers; install it from the commit that was used:
sed 's#diffusers==0.38.0.dev0#diffusers @ git+https://github.com/huggingface/diffusers.git@0325ca4c5938a7e300f3e3b9ee7ec85f52d01bb5#' \
    env/environment-loop_env.yml > /tmp/environment-loop_env.yml
conda env create -p $LOOP_SCRATCH/conda_envs/loop_env -f /tmp/environment-loop_env.yml
```

Regenerating the figures and tables from the shipped aggregates needs only Python 3 with numpy and matplotlib.
Package versions and cluster modules: `env/README.md`.

All paths come from `config.py`; `python3 config.py` prints them. Set two environment variables:
- `LOOP_ROOT`: project tree. It holds the cohort table, ChexGen, the observer checkpoint, the run folders
  (`results/`), the analysis outputs (`analysis/`), the reference embeddings and the reader-study files.
- `LOOP_SCRATCH`: MIMIC-CXR files, model caches and conda environments.

Without them, `LOOP_ROOT` is `results_aggregate/`. The SLURM launchers in `slurm/` are submitted from the
repository root; adapt their partition and module lines to your cluster.

## Input data

- **MIMIC-CXR-JPG 2.1.0** (images, metadata, CheXpert labels, splits) and **MIMIC-CXR 2.1.0** (reports) from
  PhysioNet (credentialed access), placed under:
  - `$MIMIC_DIR/cxr_jpg/physionet.org/files/mimic-cxr-jpg/2.1.0`;
  - `$MIMIC_DIR/cxr_reports/physionet.org/files/mimic-cxr/2.1.0`.
- **ChexGen** code and weights (`finetune_impression_512.pth`) in `$CHEXGEN_DIR`.
- **Hugging Face models** in `$HF_HOME`:
  - MAIRA-2 (`microsoft/maira-2`);
  - the `stabilityai/sd-vae-ft-ema` VAE;
  - `emilyalsentzer/Bio_ClinicalBERT`;
  - BiomedCLIP.
- The DeepFloyd `t5-v1_1-xxl` encoder in `$T5_CACHE_DIR`.
- **CheXagent-2-3b** in `$CHEXAGENT_DIR`.

Study-id lists of the anchor sets, and the seed and anomaly records of the runs, are in `docs/ids/`,
`docs/seeds/` and `docs/RUN_NOTES.md`.

## Usage

Regenerate every figure panel and table of the paper from the shipped aggregates (`results_aggregate/`;
no data access, no GPU):

```bash
bash reproduce.sh          # -> out/figures_main, out/figures_supp, out/tables
```

The full pipeline, in order:

1. Build the cohort table (the 1,081-study cohort is the test split with a FINDINGS section):
   ```bash
   sbatch slurm/build_cohort.sh       # data/build_cohort.py --consort; then copy processed_data.csv to $DATA_CSV
   ```
2. Train and apply the observer (MedCLIP-XR-512, `best_model.pth` = epoch 27; reference corpus; BiomedCLIP
   re-embedding of the main run once step 3 is done):
   ```bash
   sbatch slurm/train_observer.sh     # observer/train.py
   sbatch slurm/embed_corpus.sh       # observer/embed.py --mode corpus --model medclip
   sbatch slurm/embed_biomedclip.sh   # observer/embed.py --mode run --model biomedclip
   ```
3. Run the loop: main run, Lyapunov replicates, sampler sweeps, CheXagent-2-3b loop:
   ```bash
   sbatch slurm/loop_main.sh          # run_loop.py --studies all --K 100 --resume     -> results/chexgen_long
   sbatch slurm/loop_lyapunov.sh      # 20 anchors x 10 replicates, K = 100            -> results/chexgen_lyapunov_long
   sbatch slurm/loop_cfg_sweep.sh     # guidance s in {2, 7}, K = 5                    -> results/chexgen_cfg_sweep
   sbatch slurm/loop_step_sweep.sh    # steps T in {25, 50}, K = 5                     -> results/chexgen_step_sweep
   sbatch slurm/loop_chexagent.sh     # CheXagent-2-3b <-> ChexGen, 100 anchors, K = 100 -> results/chexagent
   ```
4. Run the analyses (every `analysis/*.py` with the paper's arguments; outputs in `$ANALYSIS_DIR`):
   ```bash
   sbatch slurm/analyses.sh
   ```
5. Make the figures and tables:
   ```bash
   python figures/make_figures.py --set main --panels all --out_dir out/figures_main
   python figures/make_figures.py --set supp --panels all --out_dir out/figures_supp
   python tables/make_tables.py --out_dir out/tables
   ```

A single study for a quick test (1 GPU, about 45 GB):
`python loop/run_loop.py --studies 50014127 --K 3 --out_dir /tmp/one_study --skip_self_test`.
Seeds, the 15 trajectories with execution anomalies, and how to rerun the exclusion analysis of Note S12 are
described in `docs/RUN_NOTES.md`. Model settings are in `docs/MODEL_SETTINGS.md`.

## Paper items

Each panel is a `--panels` key of `figures/make_figures.py` and is written as `<key>.png`. Panels with a
separate legend also write `<key>_legend.png`, and panels with an in-axes legend write `<key>_naked.png`. Tables
are written by `tables/make_tables.py` as `Table<n>.tex`. Inputs are relative to `$ANALYSIS_DIR`.

| item | content | script → output | input |
|---|---|---|---|
| Figure 1 | loop diagram and example trajectory | drawn by hand (`docs/fig1.png`) | — |
| Figure 2 | CheXpert profile distributions at GT and k = 1, 10, 100 | `profiles.py` → `Figure2A`–`Figure2D` (GT, k = 1, 10, 100) | `block_K_results.json` |
| Figure 3A,B | mode lift at K = 10 and K = 100 | `profiles.py` → `Figure3A`, `Figure3B`, `Figure3AB_legend.png` | `block_K_results.json` |
| Figure 3C | patient-specific similarity | `identity.py` → `Figure3C` | `identity_retrieval/main/` |
| Figure 3D | R@10 | `identity.py` → `Figure3D` | `identity_retrieval/main/` |
| Figure 4A | entropy | `profiles.py` → `Figure4A`, `Figure4A_legend.png` | `block_K_results.json` |
| Figure 4B | divergence rates | `run_loop.py --noise_replicates 10` → `dynamics.py` block B → `Figure4B`, `Figure4B_legend.png` | `analysis_results.json` |
| Figure 4C | tortuosity | `long_horizon.py` block A → `Figure4C` | `long_horizon_results.json` |
| Figure 4D | position autocorrelation | `long_horizon.py` block J → `Figure4D`, `Figure4D_legend.png` | `long_horizon_results.json` |
| Figure 5A | OCV composition | `profiles.py` → `Figure5A` | `block_K_results.json` |
| Figure 5B | OCV categories | `profiles.py` → `Figure5B` | `block_K_results.json` |
| Figure 5C | label fold change | `profiles.py` → `Figure5C` (`--set supp`) | `block_K_results.json` |
| Figure 5D | label trajectories | `profiles.py` → `Figure5D`, `Figure5D_legend.png` (`--set supp`) | `block_K_results.json` |
| Figure 6A | reader-study design | drawn by hand | — |
| Figure 6B,C | reader accuracy; taxonomy agreement | `reader_study/analyze.py` → `Figure6BC` (left B, right C) | `reader_study/results.json` |
| Figure 6D,E | two observers | `observer/embed.py --mode run` → `identity.py --emb_root` → `Figure6DE` | `identity_retrieval/{main,biomedclip}/` |
| Figure 6F,G | two report generators | `run_loop.py --report_model chexagent` → `identity.py` → `Figure6FG` | `identity_retrieval/{chexagent,shared100}/` |
| Table 1 | single-pass identity controls | `identity.py` → `make_tables.py` → `Table1.tex` | `identity_retrieval/main/` |
| Figure S1 | dependence relative to the source and the first output | `dynamics.py` block E → `FigureS1` | `analysis_results.json` |
| Figure S2 | estimator calibration and neighbor-count sensitivity | `mi_calibration.py`, `dynamics.py` block E → `FigureS2` | `mi_calibration.json`, `analysis_results.json` |
| Figure S3 | divergence rates versus horizon (synthetic and medical) | `lyapunov_synthetic.py`, `dynamics.py` block B → `FigureS3` | `lyapunov_synthetic.json`, `analysis_results.json` |
| Figure S4 | sensitivity to ChexGen sampling settings | `run_loop.py --cfg_scale / --steps`, `--sweep_summary` → `FigureS4` | `results/chexgen_{cfg,step}_sweep/sweep_summary.json` |
| Figure S5 | gap statistic under two reference distributions | `profiles.py --gap_perm_n 100` → `FigureS5` | `block_K_results.json` |
| Figure S6 | cluster structure in three representations | `dynamics.py` block C → `FigureS6` | `analysis_results.json` |
| Figure S7 | source pathology versus embedding clusters | `dynamics.py` block F → `FigureS7` (panels A and B) | `analysis_results.json` |
| Figure S8 | finding frequencies in original and generated empty-profile reports | `profiles.py` → `FigureS8` | `block_K_results.json` |
| Figure S9 | distance to the observer's training embeddings | `observer/embed.py --mode corpus` → `knn_alignment.py` → `FigureS9`; exemplar `FigureS9_exemplar` (`FigureS9_exemplar_*.png`) | `I_geometry_summary.json`; the exemplar also reads the run folder and the reference corpus |
| Figure S10 | displacement and step size | `long_horizon.py` block A → `FigureS10A`, `FigureS10B` | `long_horizon_results.json` |
| Figure S11 | position similarity and neighbor overlap | `long_horizon.py` block J → `FigureS11` | `long_horizon_results.json` |
| Table S1 | retrieval and similarity across iterations | `identity.py` → `TableS1.tex` | `identity_retrieval/main/` |
| Table S2 | two report generators on the same 100 studies | `second_pair.py`, `identity.py` → `TableS2.tex` | `second_pair/second_pair.json`, `identity_retrieval/{chexagent,shared100}/` |
| Table S3 | two observers | `identity.py` → `TableS3.tex` | `identity_retrieval/{main,biomedclip}/` |
| Table S4 | matching by reader | `reader_study/analyze.py` → `per_reader.csv`, `clinician_results.md` | `reader_study/` |
| Table S5 | taxonomy agreement with clinicians | `reader_study/analyze.py` → `results.json` (E5), `e5_regex_validation.csv` | `reader_study/results.json` |
| Table S6 | empty-profile categories over time | `profiles.py` → `tables/K_empty_class_breakdown.tsv` | — |
| Table S7 | recurring wording | `profiles.py` → `tables/K_empty_examples.tsv` (report text; not shipped) | run folder |
| Table S8 | taxonomy groups | the taxonomy defined in `analysis/profiles.py`: `OOV_PATTERN_GROUPS` (18 groups, 73 patterns, in priority order) and `EXPLICIT_NORMAL_PATTERNS` (20 patterns) | — |
| Table S9 | CheXpert labels across iterations | `profiles.py` → `TableS9.tex` | `block_K_results.json` |
| Table S10 | late-window persistence (ratios to random references, lags 1 to 50) | `long_horizon.py` block J → `long_horizon_results.json` (`J`): `autocorr_late_mean` / `random_pair_autocorr` and `knn_jaccard_late_mean` / `random_pair_jaccard` | — |
| Table S11 | model and run settings | `docs/MODEL_SETTINGS.md`, `docs/RUN_NOTES.md` | — |

Paper items this repository does not produce:
- Figures 1 and 6A (drawn by hand; Figure 1 is included as `docs/fig1.png`).
- The text of Table S7, which is generated-report text and is not distributed.
- Note S11 and Figures S12–S13 (natural-image loop).

## Data and model availability

No MIMIC-CXR data and no model weights are distributed with this repository. MIMIC-CXR-JPG and MIMIC-CXR are
available through PhysioNet to credentialed users who sign the data use agreement
(<https://physionet.org/content/mimic-cxr-jpg/2.1.0/>, <https://physionet.org/content/mimic-cxr/2.1.0/>).

`results_aggregate/` holds aggregate numbers only: cohort means, curves, counts and CheXpert label names
(`results_aggregate/MANIFEST.md`). MIMIC-CXR study ids appear in `docs/ids/`, `docs/seeds/` and the sweep
summaries, where they identify anchors and seed regimes.

External models, each under its own licence and terms of use:

| role | model | source |
|---|---|---|
| report generator | MAIRA-2 | Hugging Face `microsoft/maira-2` (gated) |
| image generator | ChexGen | <https://github.com/YuanfengJi/ChexGen>; uses `stabilityai/sd-vae-ft-ema` and DeepFloyd `t5-v1_1-xxl` |
| second report generator | CheXagent-2-3b | Hugging Face `StanfordAIMI/CheXagent-2-3b` |
| observer | MedCLIP-XR-512 | trained with this repository (`observer/`); text tower `emilyalsentzer/Bio_ClinicalBERT`, image tower timm `vit_base_patch16_224` |
| second observer | BiomedCLIP | Hugging Face `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` |

Revisions and settings: `docs/MODEL_SETTINGS.md`. The natural-image analysis of Note S11 (Figures S12 and
S13) is not part of this repository.

## Citation

See `CITATION.cff`.

## License

The code is released under the Apache License 2.0 (`LICENSE`). Models and data keep their own licences.

## Intended use

This repository is for research only. It is not a medical device and must not be used for diagnosis,
treatment or any other clinical decision.
