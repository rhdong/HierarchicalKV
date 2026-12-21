#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
: "${root:?set the authorized lease-scoped runtime root}"
cd "$root"
export PATH="$root/cuda/bin:$PATH"
export LD_LIBRARY_PATH="$root/cuda/lib64:${LD_LIBRARY_PATH:-}"
export TMPDIR="$root/tmp" CUDA_CACHE_PATH="$root/cache/cuda"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$root/results/lowload-audited-build" "$root/perf-audited"
python3 - <<'PY'
from pathlib import Path
import hashlib,json
p=Path(".");m=json.loads((p/"source-sha256.json").read_text())
benchmark=json.loads((p/"benchmark-sources.sha256.json").read_text())
for n,h in benchmark.items():
    assert n not in m or m[n]==h,("conflicting input manifests",n)
    m[n]=h
for n,h in m.items(): assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
versions=json.loads((p/"final-native/versions.json").read_text())
names=[n for n in m if n in ("perf/lookup.cu","perf/fig3") or n.startswith(("candidate-core/include/","before-cuco/include/"))]
assert "perf/lookup.cu" in names and "perf/fig3" in names
assert any(n.startswith("candidate-core/include/") for n in names) and any(n.startswith("before-cuco/include/") for n in names)
for n in names: assert hashlib.sha256((p/n).read_bytes()).hexdigest()==m[n],n
assert m["perf/fig3"]=="7042b233ec9010d19ceb509dbcdeeef999a09c45da3bafcac4ed44b626dacd61"
audit=json.loads((p/"micro-audit/source-manifest.json").read_text())
assert hashlib.sha256((p/"perf/lookup.cu").read_bytes()).hexdigest()==audit["original_source_sha256"]==m["perf/lookup.cu"]
new_sha=hashlib.sha256((p/"micro-audit/audited-lookup.cu").read_bytes()).hexdigest()
assert new_sha==audit["audited_source_sha256"]
(p/"results/lowload-audited-build/audit-source.sha256").write_text(new_sha+"\n")
(p/"results/lowload-audited-build/inputs.json").write_text(json.dumps(dict(
    baseline_revision="1bc7657b9f25a23c0b460513e943e89f30f2481d",
    candidate_revision=versions["combined"],
    audited_source_sha256=new_sha, audit_schema="resident_snapshot_v1",
    frozen_inputs_sha256={n:m[n] for n in names}),indent=2)+"\n")
PY
IFS= read -r audit_source_sha < "$root/results/lowload-audited-build/audit-source.sha256"
failed=0
for spec in "8 8388608" "16 8388608" "32 8388608" "64 8388608" "32 134217728"; do
  read -r dim capacity <<<"$spec"
  for arm in base candidate; do
    include="$root/before-cuco/include"; feature=0
    if [[ "$arm" == candidate ]]; then include="$root/candidate-core/include"; feature=1; fi
    binary="$root/perf-audited/$arm-d$dim-c$capacity"
    log="$root/results/lowload-audited-build/$arm-d$dim-c$capacity"
    cmd=("$root/cuda/bin/nvcc" -std=c++17 -O3 -lineinfo -arch=sm_90 -Xcompiler=-pthread
         -DKIND=4 "-DBENCH_DIM=$dim" "-DBENCH_CAPACITY=$capacity"
         "-DCANDIDATE_OPTIONS=$feature" "-DAUDIT_SOURCE_SHA256=\"$audit_source_sha\"" "-I$include" "$root/micro-audit/audited-lookup.cu" -o "$binary")
    printf '%q ' "${cmd[@]}" > "$log.command"
    printf '\n' >> "$log.command"
    status=0
    timeout --kill-after=10s "${LOWLOAD_BUILD_TIMEOUT_S:-1800}s" "${cmd[@]}" > "$log.log" 2>&1 || status=$?
    printf '%s\n' "$status" > "$log.exit"
    if [[ "$status" == 0 ]]; then sha256sum "$binary" > "$log.elf.sha256"; else failed=1; fi
  done
done
exit "$failed"
