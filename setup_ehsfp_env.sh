#!/usr/bin/env bash
# Set up a fresh machine for the E-HSFP runs.
# Usage:  bash setup_ehsfp_env.sh            (run from the cloned repo's root)
set -euo pipefail

ENV_NAME=${ENV_NAME:-ehsfp}
PY_VER=${PY_VER:-3.10}
BRANCH=${BRANCH:-revision/ehsfp-diagnostics}
CODE_DIR=${CODE_DIR:-"Sources for coding"}       # code folder inside the repo
DATA_DIR=${DATA_DIR:-$HOME/data}                 # datasets live outside the repo

echo "== 1. Repo and branch"
git fetch --all
git checkout "$BRANCH"
git pull --ff-only
echo "commit: $(git rev-parse --short HEAD)"

echo "== 2. GPU and driver"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
DRV_CUDA=$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9]+\.[0-9]+' || echo "0")
echo "driver supports CUDA up to: $DRV_CUDA"
# choose the newest PyTorch CUDA build the driver supports
if   awk "BEGIN{exit !($DRV_CUDA >= 12.4)}"; then TORCH_CUDA=cu124
elif awk "BEGIN{exit !($DRV_CUDA >= 12.1)}"; then TORCH_CUDA=cu121
elif awk "BEGIN{exit !($DRV_CUDA >= 11.8)}"; then TORCH_CUDA=cu118
else echo "Driver too old for current PyTorch builds (CUDA $DRV_CUDA)"; exit 1; fi
echo "PyTorch build: $TORCH_CUDA"

echo "== 3. Conda env '$ENV_NAME'"
source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | grep -qE "^$ENV_NAME\s"; then
  echo "env exists, reusing"
else
  conda create -y -n "$ENV_NAME" "python=$PY_VER"
fi
conda activate "$ENV_NAME"

echo "== 4. Packages"
cd "$CODE_DIR"
# Pinned torch version: read from requirements.txt if present, else latest for the CUDA build
TORCH_PIN=$(grep -iE '^torch(==|>=)' requirements.txt 2>/dev/null | head -1 || true)
TV_PIN=$(grep -iE '^torchvision(==|>=)' requirements.txt 2>/dev/null | head -1 || true)
pip install --upgrade pip
pip install ${TORCH_PIN:-torch} ${TV_PIN:-torchvision} --index-url "https://download.pytorch.org/whl/$TORCH_CUDA"
if [ -f requirements.txt ]; then
  grep -viE '^(torch|torchvision|torchaudio)([=<> ]|$)' requirements.txt > /tmp/req_no_torch.txt || true
  pip install -r /tmp/req_no_torch.txt
fi
pip install pytest scipy pandas pyyaml matplotlib

echo "== 5. Check CUDA from Python"
python - <<'PY'
import torch, sys
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda build", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA not available"
print("GPU:", torch.cuda.get_device_name(0))
x = torch.randn(2048, 2048, device="cuda"); print("matmul ok:", float((x @ x).mean()) == float((x @ x).mean()))
PY

echo "== 6. CIFAR-100 (download once)"
mkdir -p "$DATA_DIR"
python - <<PY
import torchvision
for train in (True, False):
    torchvision.datasets.CIFAR100(root="$DATA_DIR", train=train, download=True)
print("CIFAR-100 ready in $DATA_DIR")
PY

echo "== 7. Tests (CPU)"
CUDA_VISIBLE_DEVICES="" python -m pytest -q || { echo "Tests failed - fix before running experiments"; exit 1; }

echo
echo "Done. Next time:  conda activate $ENV_NAME && cd \"$(pwd)\""
echo "Point the data path in configs/revision/hsfp_setup_cifar100.yaml to: $DATA_DIR"
