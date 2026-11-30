#!/usr/bin/env bash
# Start N lanes draining the end-to-end merge-rule queue in tmux session "e2e-lanes".
#   launch_e2e_lanes.sh [N_LANES]      (default 2)
#
# Uses the existing lane system (scripts/misfp/merge_ablation/queue_lane_e2e.sh -> journal_run.sh run_exp)
# but with its own RESULTS_ROOT, so markers / logs / provenance live under
# results/misfp/merge_ablation/e2e and nothing under results/journal_v1 is touched.
# ROUNDS=200 (paper protocol). The queue pre-creates FINAL_COLLECTED so the lane does not run the
# journal campaign's collect_all.sh / autostop.sh when the queue drains.
# Stop safely:  touch results/misfp/merge_ablation/e2e/.markers/STOP_ALL   (lanes exit after their run)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
N=${1:-2}
E=results/misfp/merge_ablation/e2e
PYBIN=/home/dung/misfp_work/venv/bin
mkdir -p "$E/outputs" "$E/lanes"
$PYBIN/python scripts/misfp/merge_ablation/build_queue_e2e.py
tmux has-session -t e2e-lanes 2>/dev/null || tmux new-session -d -s e2e-lanes -n ctl "bash"
for i in $(seq 0 $((N - 1))); do
  cat > "$E/lanes/lane$i.sh" <<EOF
#!/usr/bin/env bash
cd "$PWD" || exit 1
export PATH="$PYBIN:\$PATH" RESULTS_ROOT="$E" OUT_ROOT="$PWD/$E/outputs" ROUNDS=200 GPU_ID=0 \\
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MIN_FREE_GB=10
exec scripts/misfp/merge_ablation/queue_lane_e2e.sh "$E/queue/master.queue" lane$i >> "$E/lanes/lane$i.out" 2>&1
EOF
  chmod +x "$E/lanes/lane$i.sh"
  tmux new-window -d -t e2e-lanes -n lane$i "$PWD/$E/lanes/lane$i.sh"
  echo "started lane$i"
  sleep 30   # stagger so the two lanes do not pick the same first run
done
