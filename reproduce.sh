#!/bin/bash
# Regenerate every figure panel and table of the paper from results_aggregate/ (no data access, no GPU).
# Needs Python 3 with numpy and matplotlib. Outputs: out/figures_main (Figure2A ... Figure5B), out/figures_supp
# (Figure5C ... FigureS11), out/tables (Table1.tex ... TableS9.tex).
set -euo pipefail
cd "$(dirname "$0")"
unset RESULTS_DIR ANALYSIS_DIR REF_EMB_DIR READER_DIR DATA_CSV OBSERVER_DIR MEDCLIP_CKPT
export LOOP_ROOT="$PWD/results_aggregate" LOOP_SCRATCH="$PWD/results_aggregate/scratch"
PY="${PYTHON:-python3}"
"$PY" figures/make_figures.py --set main --panels all --out_dir out/figures_main
"$PY" figures/make_figures.py --set supp --panels all --out_dir out/figures_supp
"$PY" tables/make_tables.py --out_dir out/tables
