#!/usr/bin/env bash
# Build the device-only dictionary adapter with explicitly supplied dependencies.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=${1:?output directory}
cuco=${2:?cuCollections source directory}
cccl=${3:?CCCL source directory}
mkdir -p "$out"
"${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_90 --expt-extended-lambda \
  -DBASELINE_CAPACITY="${CAPACITY:-1048576}" \
  -DBASELINE_BATCH_SIZE="${BATCH_SIZE:-65536}" \
  -DBASELINE_WARMUP=1 -DBASELINE_RUNS=1 \
  -I"$cccl/libcudacxx/include" -I"$cccl/thrust" -I"$cccl/cub" \
  -I"$cuco/include" "$src/cuco_indexed.cu" -o "$out/cuco_indexed"
git -C "$cuco" rev-parse HEAD > "$out/cuco-revision.txt"
git -C "$cccl" rev-parse HEAD > "$out/cccl-revision.txt"
"${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_90 --expt-extended-lambda \
  -I"$cccl/libcudacxx/include" -I"$cccl/thrust" -I"$cccl/cub" \
  -I"$cuco/include" "$src/cuco_rebuild_review.cu" -o "$out/cuco_rebuild_review"
