#!/usr/bin/env bash
# 3-round smoke test of each end-to-end setting with kl_greedy (merge counts per site per round).
#   smoke_e2e.sh [rule]       default rule kl_greedy
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
PY=${PY:-/home/dung/misfp_work/venv/bin/python}
RULE=${1:-kl_greedy}
R_SMOKE=${SMOKE_DIR:-results/misfp/merge_ablation/e2e/smoke}
R=${SMOKE_DIR:-results/misfp/merge_ablation/e2e/smoke}
CFG=configs/classification/misfp/cifar100_misfp_k4_resnet50_5_10.yaml
declare -A SET
SET[S1]=""
SET[S2]="--set misfp_edge_pool_cap=2"          # was client budget 2.0: it never bound (0 client merges), see E2E_SUMMARY.md
SET[S3]="--set misfp_edge_out_cap=2"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for S in ${SETTINGS:-S1 S2 S3}; do
  eid=smoke_${S}_${RULE}_s1
  rm -rf "$R/$eid"
  $PY scripts/misfp/merge_ablation/provrun.py --prov $R/provenance/$eid.json --eid $eid --seed 1 --gpu 0 --log $R/logs/$eid.log -- \
    $PY main.py --task classification --method misfp --cfg $CFG --seed 1 --set epochs=3 \
    --set output_dir=$R/$eid --set partition=dirichlet --set dirichlet_alpha=0.1 \
    --set misfp_merge_rule=$RULE ${SET[$S]}
  echo "$eid rc=$?"
done
echo SMOKE_DONE
