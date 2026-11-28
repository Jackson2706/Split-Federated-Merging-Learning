#!/usr/bin/env bash
# Start the fill_blanks queue in tmux session "ehsfp". Usage: bash launch_fill_blanks.sh JOBS MIN_FREE_GB
JOBS=${1:-1}; MINFREE=${2:-6}
cd "$(dirname "$0")"
tmux new-session -d -s ehsfp
tmux send-keys -t ehsfp "source \"\$(conda info --base)/etc/profile.d/conda.sh\" && conda activate ehsfp && unset PYTHONPATH && export OMP_NUM_THREADS=4 && cd \"$(pwd)\" && nice -n 5 python run_queue.py --manifest fill_blanks.csv --jobs $JOBS --device 0 --min-free-gb $MINFREE --retries 1" Enter
