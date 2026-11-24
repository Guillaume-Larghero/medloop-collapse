#!/bin/bash
#SBATCH -p short
#SBATCH -c 8
#SBATCH -t 0-12:00
#SBATCH --mem=96G
#SBATCH -J analyses
#SBATCH -o logs/analyses_%A_%a.out
#SBATCH -e logs/analyses_%A_%a.err
# All aggregate analyses with the paper's arguments, then figures and tables. CPU.
# Optional: MAIN_RUN=<run folder> (default $RESULTS_DIR/chexgen_long), ANALYSIS_OUT=<output folder>
# (default $ANALYSIS_DIR), METRICS_OVERRIDE=<dir> (second_pair.py --override_metrics_dir; docs/RUN_NOTES.md).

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

L="${MAIN_RUN:-$RESULTS_DIR/chexgen_long}"; O="${ANALYSIS_OUT:-$ANALYSIS_DIR}"; R="$O/identity_retrieval"
export ANALYSIS_DIR="$O"                    # figures/ and tables/ read their inputs from here
python "$LOOP_REPO/analysis/profiles.py"       --trajectory_dir "$L" --data_csv "$DATA_CSV" --out_dir "$O" --use_chexpert auto --soft_K_range 2,25 --gap_perm_n 100
python "$LOOP_REPO/analysis/surface_form.py"   --main_dir "$L" --data_csv "$DATA_CSV" --out_dir "$O" --use_chexpert auto
python "$LOOP_REPO/analysis/long_horizon.py"   --long_dir "$L" --ref_dir "$REF_EMB_DIR" --out_dir "$O" --data_csv "$DATA_CSV" --use_chexpert auto --K_max 100 --blocks A,J
python "$LOOP_REPO/analysis/knn_alignment.py"  --main_dir "$L" --ref_dir "$REF_EMB_DIR" --out_dir "$O" --k_nn 10 --mipd_max 2000 --align_max 1000
python "$LOOP_REPO/analysis/persistence.py"    --main_dir "$L" --out_dir "$O" --k_nn 10 --mipd_max 2000 --lags 1 2 3 5
python "$LOOP_REPO/analysis/mi_calibration.py" --out_dir "$O"
python "$LOOP_REPO/analysis/lyapunov_synthetic.py" --out_dir "$O"
python "$LOOP_REPO/analysis/dynamics.py"       --main_dir "$L" --lyapunov_dir "$RESULTS_DIR/chexgen_lyapunov_long" --ref_dir "$REF_EMB_DIR" --out_dir "$O" --data_csv "$DATA_CSV" --blocks A B C D E F --n_permutations 1000
python "$LOOP_REPO/analysis/duplicate_reports.py" --trajectory_dir "$L" --out_dir "$O"
python "$LOOP_REPO/analysis/identity.py" --trajectory_dir "$L" --out_dir "$R/main" --tag "MAIRA-2<->ChexGen, MedCLIP-XR-512 observer"
python "$LOOP_REPO/analysis/identity.py" --trajectory_dir "$L" --emb_root "$RESULTS_DIR/embeddings_biomedclip" --out_dir "$R/biomedclip" --tag "MAIRA-2<->ChexGen, BiomedCLIP observer"
python "$LOOP_REPO/analysis/identity.py" --trajectory_dir "$RESULTS_DIR/chexagent" --out_dir "$R/chexagent" --tag "CheXagent-2-3b<->ChexGen, MedCLIP-XR-512 observer (100 anchors)"
python "$LOOP_REPO/analysis/identity.py" --trajectory_dir "$L" --study_subset_dir "$RESULTS_DIR/chexagent" --out_dir "$R/shared100"
python "$LOOP_REPO/analysis/second_pair.py" --main_dir "$L" --chexagent_dir "$RESULTS_DIR/chexagent" --data_csv "$DATA_CSV" --out_dir "$O/second_pair" ${METRICS_OVERRIDE:+--override_metrics_dir "$METRICS_OVERRIDE"}
python "$LOOP_REPO/figures/make_figures.py" --set main --panels all --out_dir "$O/figures"
python "$LOOP_REPO/figures/make_figures.py" --set supp --panels all --out_dir "$O/figures_supp"
python "$LOOP_REPO/tables/make_tables.py" --out_dir "$O/tables_tex"
