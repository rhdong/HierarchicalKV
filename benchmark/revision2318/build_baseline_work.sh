#!/usr/bin/env bash
# Explicit dependency roots; no downloads or vendor-source changes.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=${1:?output directory}
warpcore=${2:?WarpCore source}
bght=${3:?BGHT source}
helpers=${4:?GPU helpers source}
kiss=${5:?KISS RNG source}
cccl=${6:?CCCL source}
mkdir -p "$out"
for kind in 0 1 2; do
  "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_90 --expt-relaxed-constexpr --extended-lambda \
    -DBASELINE_KIND="$kind" -I"$warpcore/include" -I"$bght/include" \
    -I"$helpers/include" -I"$kiss/include" -I"$cccl/libcudacxx/include" \
    -I"$cccl/thrust" -I"$cccl/cub" \
    "$src/baseline_work_review.cu" -o "$out/baseline_work_$kind"
done
for name in warpcore bght helpers kiss cccl; do
  git -C "${!name}" rev-parse HEAD > "$out/$name-revision.txt"
done
