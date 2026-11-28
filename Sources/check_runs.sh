#!/usr/bin/env bash
# Status of the fill_blanks runs: GPU memory per process, last queue lines, latest round per running job.
cd "$(dirname "$0")"
echo "== GPU"; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null
echo "== queue"; tail -n 8 results/queue_status.log 2>/dev/null
echo "== running"
for d in results/*/; do
  [ -f "$d/DONE" ] && continue; [ -f "$d/metrics.csv" ] || continue
  python3 - "$d" <<'PY'
import csv, sys, os
d = sys.argv[1]; rows = list(csv.DictReader(open(os.path.join(d, "metrics.csv"))))
if rows:
    r = rows[-1]; k = next((c for c in ("val_accuracy", "test_accuracy", "accuracy") if c in r), None)
    print(f"{os.path.basename(os.path.normpath(d)):18s} round {r.get('round','?'):>4} {k}={r.get(k,'?')}")
PY
done
echo "== done: $(ls results/*/DONE 2>/dev/null | wc -l) / $(($(wc -l < fill_blanks.csv)-1))"
