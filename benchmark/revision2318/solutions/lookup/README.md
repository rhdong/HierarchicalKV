# Sparse single-bucket lookup

This opt-in build uses HKV's existing four-thread lookup path for known sparse tables. It retains the read lock. The hint applies to the values-and-hit-mask overload with 64-bit unsigned keys, 32 FP32 components, 128 slots per bucket, device-only storage, no score output and API locking enabled. Dual mode, tiered storage, other overloads and out-of-scope inputs keep their original dispatch.

Use the same macro setting for all translation units in a binary. Leave the macro undefined for normal builds, including workloads whose occupancy may change substantially. This is an explicit deployment choice. It performs no occupancy sampling or additional stream synchronization. The low-load hint selects a path only and does not affect reported occupancy.

Run from the repository root with an empty scratch directory and the pinned core available locally.

```bash
set -euo pipefail
src=benchmark/revision2318
out=$(mktemp -d)
git archive c79175830d5110b0d76868dc465ee0415ba080e4 include benchmark/benchmark_util.cuh | tar -C "$out" -xf -
(cd "$out" && git apply -) < "$src/solutions/lookup/sparse_lookup.patch"
flags=(-std=c++17 -O3 -arch=sm_90 --expt-relaxed-constexpr --extended-lambda
       -I"$out/include" -I"$out/benchmark" -Xcompiler=-pthread)
nvcc "${flags[@]}" -DKIND=4 "$src/figure6_work.cu" -o "$out/fig4"
nvcc "${flags[@]}" -DHKV_PREFER_SPARSE_LOOKUP=1 -DKIND=4 "$src/figure6_work.cu" -o "$out/lookup"
nvcc "${flags[@]}" -DHKV_PREFER_SPARSE_LOOKUP=1 "$src/solutions/lookup/lookup_test.cu" -o "$out/lookup_test"
"$out/lookup_test"
mkdir "$out/results"
for seed in 12345 12346 12347 12348 12349; do
  arms=(fig4 lookup)
  if ((seed % 2)); then arms=(lookup fig4); fi
  for arm in "${arms[@]}"; do
    prefix="$out/results/sparse-$seed-$arm"
    rc=0
    "$out/$arm" 25 "$seed" > "$prefix.stdout" 2> "$prefix.stderr" || rc=$?
    echo "$rc" > "$prefix.exit"
  done
done
python3 "$src/solutions/lookup/validate.py" "$out/results"
```

The functional test exercises both sparse and locally full buckets with colliding keys wrapping across a bucket boundary. It checks hits, misses, erasures, a score-returning lookup, reserved keys and clear. The benchmark keeps its original arguments and value validation.

Only accept timings after validation. At 25% offered load, both arms must retain 33,554,432 rows and find all 1,048,576 keys in each measured query and the final insertion backcheck. These expectations apply to this all-hit case only.
