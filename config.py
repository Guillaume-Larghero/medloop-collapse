#!/usr/bin/env python3
"""Single source of every filesystem location used by this repository.

All paths derive from two environment variables:

  LOOP_ROOT     project tree: cohort table, ChexGen, observer checkpoint, run folders (results/),
                analysis outputs (analysis/), reference embeddings, reader-study files.
                Default: <repo>/results_aggregate, the aggregate package shipped with this repository,
                which is all figures/make_figures.py and tables/make_tables.py need.
  LOOP_SCRATCH  large files: MIMIC-CXR images and reports, model caches, conda environments.
                Default: $LOOP_ROOT/scratch

Individual locations can be overridden by the environment variables named in the ``_p(...)`` calls below
(e.g. HF_HOME, CHEXAGENT_DIR, DATA_CSV).

Python use (each script does this before anything else):
    import config; config.setup_sys_path()
    config.RESULTS_DIR / "chexgen_long"

Shell use (SLURM launchers; needs only a system python3 >= 3.6):
    eval "$(python3 "$LOOP_REPO/config.py" --shell)"
"""
import os
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent

LOOP_ROOT = Path(os.environ.get("LOOP_ROOT", REPO_DIR / "results_aggregate"))
LOOP_SCRATCH = Path(os.environ.get("LOOP_SCRATCH", LOOP_ROOT / "scratch"))


def _p(env, default):
    v = os.environ.get(env)
    return Path(v) if v else Path(default)


# ── project tree (LOOP_ROOT) ──────────────────────────────────────────────────
RESULTS_DIR       = _p("RESULTS_DIR", LOOP_ROOT / "results")            # run folders (one per experiment)
ANALYSIS_DIR      = _p("ANALYSIS_DIR", LOOP_ROOT / "analysis")          # aggregate analysis outputs
REF_EMB_DIR       = _p("REF_EMB_DIR", LOOP_ROOT / "reference_embeddings")
READER_DIR        = _p("READER_DIR", LOOP_ROOT / "reader_study")        # packet, answer keys, returned workbooks
LOG_DIR           = LOOP_ROOT / "logs"
DATA_CSV          = _p("DATA_CSV", LOOP_ROOT / "processed_data" / "processed_data.csv")
CHEXGEN_DIR       = _p("CHEXGEN_DIR", LOOP_ROOT / "ChexGen")
OBSERVER_DIR      = _p("OBSERVER_DIR", LOOP_ROOT / "observer")          # observer training outputs
MEDCLIP_CKPT      = _p("MEDCLIP_CKPT", OBSERVER_DIR / "checkpoints" / "best_model.pth")

# ── scratch (LOOP_SCRATCH) ────────────────────────────────────────────────────
HF_HOME           = _p("HF_HOME", LOOP_SCRATCH / ".cache" / "huggingface")
T5_CACHE_DIR      = _p("T5_CACHE_DIR", LOOP_SCRATCH / ".cache" / "IF_")   # ChexGen T5Embedder cache_dir
CONDA_ENVS        = LOOP_SCRATCH / "conda_envs"
LOOP_ENV          = _p("LOOP_ENV", CONDA_ENVS / "loop_env")
CHEXAGENT_ENV     = _p("CHEXAGENT_ENV", CONDA_ENVS / "chexagent_env")
MEDCLIP_ENV       = _p("MEDCLIP_ENV", CONDA_ENVS / "medclip_env")
CHEXAGENT_DIR     = _p("CHEXAGENT_DIR", LOOP_SCRATCH / "models" / "CheXagent-2-3b")
MIMIC_DIR         = _p("MIMIC_DIR", LOOP_SCRATCH / "mimic-cxr")
MIMIC_JPG_ROOT    = MIMIC_DIR / "cxr_jpg"
MIMIC_JPG_FILES   = MIMIC_JPG_ROOT / "physionet.org" / "files" / "mimic-cxr-jpg" / "2.1.0"
MIMIC_REPORT_ROOT = MIMIC_DIR / "cxr_reports"
MIMIC_REPORT_FILES = MIMIC_REPORT_ROOT / "physionet.org" / "files" / "mimic-cxr" / "2.1.0"
MIMIC_METADATA_DIR = _p("MIMIC_METADATA_DIR", MIMIC_JPG_FILES)            # mimic-cxr-2.0.0-*.csv tables
COHORT_DIR        = _p("COHORT_DIR", MIMIC_DIR / "processed_data")         # data/build_cohort.py outputs

# repo sub-folders that hold importable modules (flat layout)
_CODE_DIRS = ["loop", "analysis", "observer", "reader_study", "figures", "tables", "data"]


def setup_sys_path():
    """Make repo modules and ChexGen importable regardless of the working directory.

    Order: repo root, then each code folder (so `import run_loop`, `from CLIP...`,
    `from chexpert.extractor ...` resolve to the repo modules), then ChexGen.
    """
    wanted = [REPO_DIR] + [REPO_DIR / c for c in _CODE_DIRS] + [CHEXGEN_DIR]
    for d in reversed(wanted):
        s = str(d)
        while s in sys.path:
            sys.path.remove(s)
        sys.path.insert(0, s)


_SHELL_VARS = ["LOOP_ROOT", "LOOP_SCRATCH", "RESULTS_DIR", "ANALYSIS_DIR", "REF_EMB_DIR", "READER_DIR",
               "LOG_DIR", "DATA_CSV", "CHEXGEN_DIR", "OBSERVER_DIR", "MEDCLIP_CKPT", "HF_HOME", "T5_CACHE_DIR",
               "LOOP_ENV", "CHEXAGENT_ENV", "MEDCLIP_ENV", "CHEXAGENT_DIR", "MIMIC_DIR", "MIMIC_METADATA_DIR",
               "COHORT_DIR"]


def shell_exports():
    lines = [f'export LOOP_REPO="{REPO_DIR}"']
    for k in _SHELL_VARS:
        lines.append(f'export {k}="{globals()[k]}"')
    return "\n".join(lines)


if __name__ == "__main__":
    if "--shell" in sys.argv:
        print(shell_exports())
    else:
        for k in _SHELL_VARS:
            print(f"{k:20s} {globals()[k]}")
