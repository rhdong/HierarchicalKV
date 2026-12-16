#!/usr/bin/env bash
# Compile portable experiment drivers against the submitted HKV library.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=${1:?Provide a build directory}
mkdir -p "$out"
out=$(cd "$out" && pwd)
core=c79175830d5110b0d76868dc465ee0415ba080e4
for target in cpu_oracle cpu_oracle_e19 fa_reference; do
  "${CXX:-g++}" -std=c++17 -O2 "$src/$target.cc" -o "$out/$target"
done
if [[ ${2:-} == --cpu-only ]]; then
  exit 0
fi
if ! git -C "$src" cat-file -e "$core^{commit}"; then
  echo "Fetch $core from NVIDIA-Merlin/HierarchicalKV before building." >&2
  exit 1
fi
headers=$(mktemp -d "$out/core.XXXXXXXX")
trap 'rm -rf -- "$headers"' EXIT
repo=$(git -C "$src" rev-parse --show-toplevel)
git -C "$repo" archive "$core" include benchmark/benchmark_util.cuh | tar -xf - -C "$headers"
flags=(-std=c++17 -O3 -arch=sm_90 -I"$headers/include" -I"$headers/benchmark" -Xcompiler=-pthread)
nvcc=${NVCC:-nvcc}
for target in gpu_pilot ae3_manybucket concurrency_revision_full concurrency_formal ae3_tradeoff hybrid_return concurrency_hot_correctness lock_review score_gate_review ae3_collision selector_review policy_quality_review public_lock_progress; do
  "$nvcc" "${flags[@]}" "$src/$target.cu" -o "$out/$target"
done
"$nvcc" "${flags[@]}" -Xcompiler=-fPIC --shared "$src/hkv_bridge.cu" -o "$out/libhkv2318.so"
"$nvcc" "${flags[@]}" -Xcompiler=-fPIC --shared "$src/hkv_epoch_bridge.cu" -o "$out/libhkv2318_epoch.so"
printf '%s\n' "$core" > "$out/core-revision.txt"
