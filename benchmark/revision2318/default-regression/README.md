# Public API regression matrix

## Default options on H100 NVL

The main regression is repeated-key upsert under uniform sampling. All nine such cells at dimensions 32, 64 and 128 lost throughput. At 50% load they reached 59%–63% of master. The 16-dimensional unique path improved in all six settings.

[PR 263 at 1fdc5d3a](https://github.com/NVIDIA-Merlin/HierarchicalKV/commit/1fdc5d3acb0a4bb6b2460a3f6fb55895d2572093) divided by [master at 451f240d](https://github.com/NVIDIA-Merlin/HierarchicalKV/commit/451f240d185968d29ae022408e0bc3a8e987a4bb). Higher throughput ratios are better. The table reports geometric means across the indicated cells. The range covers individual cell means, with five independent process pairs per cell. A value near parity is not evidence of a reliable speedup.

| Operation | Dimension | Batch | Mean | Range | Slower cells |
|---|---|---|---:|---:|---:|
| find | 32, 64, 128 | unique | 1.005× | 1.001–1.010× | 0/18 |
| find | 32, 64, 128 | nonunique | 1.005× | 1.002–1.009× | 0/18 |
| assign_scores | 32, 64, 128 | unique | 1.005× | 0.945–1.054× | 6/18 |
| assign_scores | 32, 64, 128 | nonunique | 1.751× | 0.958–9.865× | 3/18 |
| insert_or_assign | 32, 64, 128 | unique | 1.004× | 0.996–1.016× | 7/18 |
| insert_or_assign | 32, 64, 128 | nonunique | 1.195× | 0.591–7.301× | 10/18 |
| insert_or_assign | 16 | unique | 1.237× | 1.159–1.348× | 0/6 |
| insert_or_assign | 16 | nonunique | 1.106× | 0.575–6.187× | 4/6 |

[Per-cell ratios](ratios.csv) and [timed windows](windows.csv) include all seeds and all slower settings. CUDA 13.0, driver 580.196.07, one exclusive H100 NVL. All ten processes passed the table size, returned value, mask and score checks. This matrix exercises repeated hits and previously unseen singletons. It excludes duplicate misses competing for the same victim. That case has separate unit tests.

See the [separate bucket-ordered gather trial](SORTED.md) for repeated keys with identical values.

## Replay

Compile the same file against two clean sets of headers. Use the same CUDA 13
toolchain, driver and exclusive H100 for both. Point `MASTER` and `PR` to the
corresponding trees and `OUT` to a new directory on local scratch. Record the
two exact revisions, GPU UUID and build commands alongside the results.

```bash
set -euo pipefail
mkdir "$OUT"
for arm in master pr; do
  root="$MASTER"
  if [[ $arm == pr ]]; then root="$PR"; fi
  nvcc -std=c++17 -O3 -arch=sm_90 -Xcompiler=-pthread -I"$root/include" \
    default_regression.cu -o "$OUT/$arm"
done
for seed in 42 43 44 45 46; do
  arms=(master pr)
  if ((seed % 2)); then arms=(pr master); fi
  for arm in "${arms[@]}"; do
    stem="$OUT/$arm-$seed"
    rc=0
    timeout 240 "$OUT/$arm" "$seed" >"$stem.stdout" 2>"$stem.stderr" || rc=$?
    echo "$rc" >"$stem.exit"
    test "$rc" -eq 0
  done
done
python3 -B test_compare.py
python3 -B compare.py "$OUT" >"$OUT/ratios.csv"
```

Each process covers 108 cells from `find`, `assign_scores` and
`insert_or_assign` at dimensions 32, 64 and 128, plus 12 upsert cells at
dimension 16 for the 64-byte probe. The table uses uint64 keys, FP32 values,
LRU scores, one stream and default options except for the dimension, fixed
1,048,576 slots and full HBM allocation. API locking stays enabled.

* Each window starts with floor(capacity × load) keys, at loads 0.25, 0.50 and 0.90.
  Consecutive positive IDs are accepted while their home bucket has space.
  Each timed call has 64,512 resident draws and 1,024 fresh IDs. Only upserts
  change occupancy, adding 7,168 keys (0.684 percentage points) in seven calls.
  The fresh IDs have reserved space. This isolates default probe costs and
  does not measure victim selection in oversubscribed buckets.
* Uniform or Zipf (exponent 0.9) samples use replacement for non-unique
  requests. Unique batches reject previously drawn ranks. Both distributions
  refer to resident draws. Fresh IDs occur once and are shuffled among them.
  The write APIs receive the actual batch uniqueness flag. Find takes the same
  keys directly. Each duplicate carries the same value.
* Each of three windows clears and refills the table, then runs find, score
  updates and upserts in order. The dimension-16 cells run only upserts.
  Each operation gets seven untimed warm-ups. Warm-up upserts use resident
  keys and preserve their values. All seven timed batches are staged in HBM.
  Wall time starts after stream synchronization and includes all seven public
  API calls through final stream synchronization. Assembly, host transfers
  and verification are outside that interval.
* The benchmark checks exact size, every hit flag, every returned hit vector
  and the final state of queried writes. A successful write must advance the
  LRU score relative to the pre-timing lookup. This checks final state for
  repeated keys. It cannot identify which concurrent writer won.
* The process rate divides raw requests by median window time. The summary
  reports the geometric mean of paired PR/master rates, each seed ratio and
  the number of slower pairs. Higher ratios favor the PR. The three windows
  reuse a trace and count as one process. The analysis rejects missing cells,
  failed checks and unpaired fingerprints. The CPU-only unit tests use
  synthetic timing data.
