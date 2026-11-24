#!/bin/bash
#SBATCH -p gpu
# Add an --account line here if your cluster requires one.
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 0-08:00
#SBATCH --mem=120G
#SBATCH -J embed_corpus
#SBATCH -o logs/embed_corpus_%A_%a.out
#SBATCH -e logs/embed_corpus_%A_%a.err
# Reference-corpus MedCLIP embeddings + UMAP.

# ── paths from config.py (LOOP_ROOT, LOOP_SCRATCH); submit from the repository root (logs -> ./logs) ──
LOOP_REPO="${LOOP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$LOOP_REPO/config.py" ] || { echo "config.py not found in LOOP_REPO=$LOOP_REPO; export LOOP_REPO=<repo root>" >&2; exit 1; }
eval "$(python3 "$LOOP_REPO/config.py" --shell)"
set -euo pipefail
module load gcc/14.2.0
module load cuda/12.8
export PATH="$LOOP_ENV/bin:$PATH"          # environment python, no activation needed (env/README.md)
export PYTHONPATH="$LOOP_REPO:$LOOP_REPO/observer:$CHEXGEN_DIR:${PYTHONPATH:-}"
export HF_HOME="$HF_HOME" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$LOOP_ROOT"

python "$LOOP_REPO/observer/embed.py" --mode corpus --model medclip --splits train validate --batch_size 64 --umap_subsample 50000 --seed 42 --out_dir "$REF_EMB_DIR"
