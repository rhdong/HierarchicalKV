#!/usr/bin/env bash
# Runs on the exclusive H100 NVL inside the package root (h100-actor.sh sets
# EVIDENCE, TMPDIR and CUDA_VISIBLE_DEVICES). Every writable path stays under
# the lease-scoped node root. Steps: verify package, install the pinned
# runtime, qualify, measure, optional diagnostic pass. Exit codes per step are
# kept in $EVIDENCE/steps; a failed gate stops the run and keeps its logs.
set -euo pipefail
umask 077
root=$PWD
ev=${EVIDENCE:?}
mkdir -p "$ev/steps" "$root/cache"/{xdg,uv,pip,cuda}
export XDG_CACHE_HOME=$root/cache/xdg UV_CACHE_DIR=$root/cache/uv PIP_CACHE_DIR=$root/cache/pip
export CUDA_CACHE_PATH=$root/cache/cuda PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE GTEST_FILTER GTEST_TOTAL_SHARDS GTEST_SHARD_INDEX GTEST_SHARD_STATUS_FILE
cfg() { python3 -c 'import json,sys; v=json.load(open("config.json"))[sys.argv[1]]; print(v if v is not None else "")' "$1"; }
step() {  # step <name> <command...>: retains command, exit, timing
  local name=$1 rc=0; shift
  printf '%q ' "$@" > "$ev/steps/$name.cmd"
  date -u +%FT%TZ > "$ev/steps/$name.started"
  "$@" > "$ev/steps/$name.log" 2>&1 || rc=$?
  date -u +%FT%TZ > "$ev/steps/$name.finished"
  echo "$rc" > "$ev/steps/$name.exit"
  return "$rc"
}
cp config.json "$ev/config.json"
step manifest sha256sum --strict -c MANIFEST.sha256
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,mig.mode.current --format=csv > "$ev/gpu.csv"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
df -Pk "$root" > "$ev/disk.txt"
(( $(awk 'NR==2{print $4}' "$ev/disk.txt") >= 12582912 ))

# Pinned runtime in a per-job venv (no shared-home cache).
chmod 700 uv
step venv ./uv venv --python /usr/bin/python3 --no-managed-python --no-python-downloads \
  --no-config "$root/venv"
step install timeout --kill-after=10s 900s ./uv pip install --python "$root/venv/bin/python" \
  --no-cache --no-config --index-url https://download.pytorch.org/whl/cu126 \
  torch==2.7.0+cu126 fbgemm-gpu==1.2.0+cu126 numpy==2.2.6 -r mirrors.txt
py=$root/venv/bin/python
./uv pip freeze --python "$py" > "$ev/runtime-packages.txt"
step probe "$py" - <<'PY'
from importlib.metadata import version
import torch, numpy
assert torch.__version__ == '2.7.0+cu126', torch.__version__
assert version('fbgemm-gpu') == '1.2.0+cu126', version('fbgemm-gpu')
assert numpy.__version__ == '2.2.6', numpy.__version__
assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == 'NVIDIA H100 NVL'
print(torch.__version__, version('fbgemm-gpu'), numpy.__version__)
PY

export PATH="$root/sanitizer:$PATH"
core=$(cfg core)
common=(--build "$root/build" --combined-core-sha "$core" --revision-root "$root/revision"
        --controls "$(cfg controls)" --order-policy "$(cfg order_policy)" --seeds "$(cfg seeds)"
        --python "$py" --timeout 1200)
[[ -n $(cfg arm_order) ]] && common+=(--arm-order "$(cfg arm_order)")
[[ $(cfg reverse_order) == True ]] && common+=(--reverse-order)
nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader -lms 100 \
  > "$ev/gpu-processes.csv" 2> "$ev/gpu-processes.stderr" & sampler=$!
trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
step plan "$py" driver/run.py plan "${common[@]}" --out "$ev/plan-unused"
step qualify "$py" driver/run.py qualify "${common[@]}" --out "$ev/qualification"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
step measure "$py" driver/run.py measure "${common[@]}" --qualification "$ev/qualification" \
  --out "$ev/measurements"
if [[ -n $(cfg diag_workloads) ]]; then
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  step diagnose "$py" driver/run.py diagnose "${common[@]}" --qualification "$ev/qualification" \
    --diag-workloads "$(cfg diag_workloads)" --diag-seeds "$(cfg diag_seeds)" --out "$ev/diagnostic"
fi
nvidia-smi -q > "$ev/nvidia-smi-after.txt"
