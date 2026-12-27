# Batch deduplication and bucket-ordered gather

The sorted path lost throughput in all 12 uniform settings and improved
in all 12 Zipf settings. Each direction held across all five process pairs
for the corresponding cell. Both paths used the same 1fdc5d3a build on
an exclusive H100 NVL with CUDA 13.0 and driver 580.196.07.

| Distribution | Repeated fraction | Sorted / fallback raw rate | 32 dimensions at 50% load, fallback → sorted |
|---|---:|---:|---:|
| Uniform | 3.25%–11.21% | 0.276–0.504× | 0.562 → 1.542 ms |
| Zipf 0.9 | 43.36%–53.12% | 38.501–120.759× | 70.441 → 1.462 ms |

[Cell ratios](sorted-ratios.csv) use the geometric mean of five paired
raw request rates, counting duplicates. [Timed windows](sort-windows.csv)
cover seven batches each. The times shown are geometric means of the five
process medians. The repeated fraction counts occurrences after the first
per batch and ranges over all inputs of that distribution.

The large Zipf ratio reflects a slow fallback under skew. The comparison
combines deduplication, reordering, a cooperative gather and the unique
upsert path. It does not isolate the effect of any one change. The table
stores identical values for repeats, and the score refresh order can change.
The result does not justify replacing the general fallback.

## Replay

Compare the two paths in the same binary. Both use the [regression matrix](README.md)
generator and value checks. Select the 24 non-unique upsert cells (4 dimensions,
3 initial loads, 2 distributions). Each process reports raw request counts,
including duplicates. Use the same candidate headers for both arms.

```bash
set -euo pipefail
mkdir "$OUT"
nvcc -std=c++17 -O3 -arch=sm_90 -Xcompiler=-pthread -I"$PR/include" \
  sorted_upsert.cu -o "$OUT/sorted"
for seed in 42 43 44 45 46; do
  arms=(fallback sorted)
  if ((seed % 2)); then arms=(sorted fallback); fi
  for arm in "${arms[@]}"; do
    stem="$OUT/$arm-$seed"
    rc=0
    timeout 240 "$OUT/sorted" "$seed" "$arm" >"$stem.stdout" 2>"$stem.stderr" || rc=$?
    echo "$rc" >"$stem.exit"
    test "$rc" -eq 0
  done
done
python3 -B compare_sorted.py "$OUT" >"$OUT/ratios.csv"
```

* The fallback arm calls `insert_or_assign` with `unique_key=false`.
* The sorted arm uses CUB to radix-sort 64-bit keys with their input indices,
  select the first index for each key and sort the selected indices by the
  13-bit home bucket. One warp per nonempty bucket run gathers keys and
  vectors. The ordinary HKV insertion kernel then runs with `unique_key=true`.
  Each call includes both sorts, compaction, count transfer to the host,
  synchronization, bucket calculation, gather and HKV itself. Workspace and
  the constant input-index sequence are allocated once outside timing.
* The per-seed ratio is sorted throughput divided by fallback throughput.
  Both arms use the same dedicated upsert sequence and seven resident-only
  warm-ups before each timed window. Compare them within this run.
* Duplicates have identical values. Grouping changes LRU refresh order and
  frequency. There is no capacity pressure beyond the reserved space for new
  keys. The experiment does not cover conflicting writers, LFU counters,
  victim selection or cooperative insertion within a bucket.
