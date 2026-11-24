#!/bin/bash
#SBATCH -p gpu
# Add an --account line here if your cluster requires one.
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 0-04:00
#SBATCH --mem=80G
#SBATCH -J loop_step_sweep
#SBATCH -o logs/loop_step_sweep_%A_%a.out
#SBATCH -e logs/loop_step_sweep_%A_%a.err
# Sampler-steps sweep T in {25, 50} (T = 100 is the main run), 20 anchors, K=5.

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

for t in 25 50; do
  python "$LOOP_REPO/loop/run_loop.py" --studies "$LOOP_REPO/docs/ids/sweep_anchors.txt" --K 5 \
      --steps "$t" --resume --out_dir "$RESULTS_DIR/chexgen_step_sweep/steps_$(printf %03d $t)" --skip_self_test
done
python "$LOOP_REPO/loop/run_loop.py" --sweep_summary "$RESULTS_DIR/chexgen_step_sweep"
