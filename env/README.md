# Software environments

Three conda environments were used, exported from the Linux GPU cluster that ran the paper (Rocky Linux 9).
`config.py` resolves their locations (`LOOP_ENV`, `CHEXAGENT_ENV`, `MEDCLIP_ENV`; default
`$LOOP_SCRATCH/conda_envs/<name>`). The SLURM launchers put the environment's python on `PATH`
(`export PATH=$LOOP_ENV/bin:$PATH`); no `conda activate` is needed.

| environment | used by | files | key versions |
|---|---|---|---|
| `loop_env` | `loop/`, `analysis/`, `figures/`, `tables/`, `observer/embed.py`, `reader_study/` | `environment-loop_env.yml` (`conda env export`), `requirements-loop_env.txt` (`pip freeze --all`) | Python 3.11.14; torch 2.5.1+cu124 (CUDA 12.4, cuDNN 9.1.0); transformers 4.51.3; diffusers 0.38.0.dev0; mmengine 0.10.7; timm 1.0.22; open_clip_torch 3.2.0; scikit-learn 1.7.2; numpy 2.2.6; umap-learn 0.5.9.post2; hdbscan 0.8.42; nltk 3.9.2 |
| `chexagent_env` | `loop/run_loop.py --report_model chexagent` (CheXagent-2-3b ↔ ChexGen) | `environment-chexagent_env.yml`, `requirements-chexagent_env.txt`, `conda-packages-chexagent_env.txt` | Python 3.11.14; torch 2.5.1; transformers 4.40.0; diffusers 0.30.0; accelerate 1.12.0 |
| `medclip_env` | `observer/train.py` (MedCLIP-XR-512 training) | `environment-medclip_env.yml`, `requirements-medclip_env.txt`, `conda-packages-medclip_env.txt` | Python 3.11.15; torch 2.6.0+cu124; transformers 5.4.0; accelerate 1.13.0; scikit-learn 1.8.0; numpy 2.4.3 |

The `requirements-*.txt` of `chexagent_env` and `medclip_env` list the name and version of every installed
distribution (from the `*.dist-info` metadata); URLs of VCS installs are not recorded.

## Creating the environments

```bash
conda env create -p $LOOP_SCRATCH/conda_envs/chexagent_env -f env/environment-chexagent_env.yml
conda env create -p $LOOP_SCRATCH/conda_envs/medclip_env   -f env/environment-medclip_env.yml
# loop_env pins a development build of diffusers that is not on PyPI; substitute the commit that was installed:
sed 's#diffusers==0.38.0.dev0#diffusers @ git+https://github.com/huggingface/diffusers.git@0325ca4c5938a7e300f3e3b9ee7ec85f52d01bb5#' \
    env/environment-loop_env.yml > /tmp/environment-loop_env.yml
conda env create -p $LOOP_SCRATCH/conda_envs/loop_env -f /tmp/environment-loop_env.yml
```

Regenerating the figures and tables from `results_aggregate/` needs only Python 3 with numpy and matplotlib
(README).

## Modules loaded by the launchers (`slurm/`)

| module | launchers |
|---|---|
| `gcc/14.2.0` | all |
| `cuda/12.8` | the GPU launchers (`train_observer`, `embed_corpus`, `embed_biomedclip`, `loop_*`) |

The module names are those of the cluster the paper ran on; adapt them to yours. The PyTorch wheels ship
their own CUDA runtime (12.4 for `loop_env` and `medclip_env`). GPUs differed between jobs, and TF32/cuDNN
autotuning was enabled, so new trajectories reproduce the paper statistically, not bit for bit. Bit-exact
re-runs of the trajectories of the paper also depend on the process RNG state (`docs/RUN_NOTES.md`).
