#!/bin/bash
#SBATCH -p short
#SBATCH -c 4
#SBATCH -t 0-12:00
#SBATCH --mem=48G
#SBATCH -J build_cohort
#SBATCH -o logs/build_cohort_%A_%a.out
#SBATCH -e logs/build_cohort_%A_%a.err
# MIMIC-CXR cohort table (processed_data.csv). CPU.

# ── paths from config.py (LOOP_ROOT, LOOP_SCRATCH); submit from the repository root (logs -> ./logs) ──
LOOP_REPO="${LOOP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$LOOP_REPO/config.py" ] || { echo "config.py not found in LOOP_REPO=$LOOP_REPO; export LOOP_REPO=<repo root>" >&2; exit 1; }
eval "$(python3 "$LOOP_REPO/config.py" --shell)"
set -euo pipefail
module load gcc/14.2.0
export PATH="$LOOP_ENV/bin:$PATH"          # environment python, no activation needed (env/README.md)
export PYTHONPATH="$LOOP_REPO:$LOOP_REPO/observer:$CHEXGEN_DIR:${PYTHONPATH:-}"
export HF_HOME="$HF_HOME" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$LOOP_ROOT"

python "$LOOP_REPO/data/build_cohort.py" --out_dir "$COHORT_DIR" --consort --no-progress
echo "copy $COHORT_DIR/processed_data.csv to $DATA_CSV to use it"
