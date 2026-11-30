#!/usr/bin/env bash
# Refresh every end-to-end output from whatever runs have finished (safe to run while lanes run).
#   scripts/misfp/merge_ablation/finalize_e2e.sh
# Missing / unfinished runs stay "missing" in every table; nothing is imputed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
PY=${PY:-/home/dung/misfp_work/venv/bin/python}
R=results/misfp/merge_ablation
export PYTHONDONTWRITEBYTECODE=1
$PY scripts/misfp/merge_ablation/e2e_collect.py --root $R      # runs.csv, e2e_summary.json, table_e2e.tex (Table XIII)
$PY scripts/misfp/merge_ablation/pareto_e2e.py --root $R        # figE2E_pareto.pdf
$PY scripts/misfp/merge_ablation/make_latex.py --root $R        # \MAEtoE... macros + paragraph + copies
$PY scripts/misfp/merge_ablation/write_e2e_summary.py --root $R # E2E_SUMMARY.md
echo "runs finished: $(ls $R/e2e/.markers/*.done 2>/dev/null | wc -l) / 32; failed: $(ls $R/e2e/.markers/*.failed 2>/dev/null | wc -l)"
