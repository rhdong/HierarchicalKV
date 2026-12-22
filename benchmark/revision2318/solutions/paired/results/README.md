# Paired results and limits

These are archived H100 NVL measurements from the measured source snapshots.
The portable build and launch scripts were assembled and checked separately.
Recomputing the archived measurements does not add repetitions. Ratios below
use the geometric mean of paired values for seeds 42 through 46. A minimum
or maximum is an observed value, not a confidence bound.

## Full-vector service

| Working budget | Demand | Throughput / C8 | Throughput / HugeCTR | Losses vs HugeCTR |
| --- | --- | ---: | ---: | ---: |
| 384 MiB | Uniform | 0.880 | 1.007 | 0/5 |
| 384 MiB | Zipf | 11.066 | 4.549 | 0/5 |
| 384 MiB | Shift | 11.117 | 4.520 | 0/5 |
| 512 MiB | Uniform | 0.874 | 0.992 | 5/5 |
| 512 MiB | Zipf | 11.370 | 4.706 | 0/5 |
| 512 MiB | Shift | 11.184 | 4.610 | 0/5 |

Each setting used five independent seed groups, 90 processes in total.
[Per-seed times](service.csv) and [cell summaries](service-cells.csv) are
in seconds for 64 batches. The 19 or 28 prefill batches are excluded. The
measured trace digest omits prefill and the full trace digest includes it.
Every implementation receives the same repeated requests, with 8,192 keys
per table across 26 tables. Both controls were paired again on the same
device. HugeCTR uses the fixed overlapped-return path. C8 is the single-bucket
control without batch coalescing. The other native and transfer controls remain
in the [original combined study](../../ae1_unified/results-20261221/README.md).

The adapter always sorts, coalesces and restores inside the timer, including
on Uniform where it loses to C8 in all ten pairs. It handles a fixed key
domain of 26 × 262,144 and 32 FP32 values per vector. Repeated entries
have identical backing values and the same batch epoch. Initial hits receive
their score before admission. Equal-score ties can change the resident set.
This result does not extend to per-occurrence LFU increments, conflicting
values, larger key domains or automatic mode selection.

The v1 host label `raw` describes the input boundary. The authoritative
native flags are `gpu_batch_dedup=true` and `host_batch_dedup=false`.
The inherited `backing_gather_payload_bytes` uses raw request misses.
Use `logical_gather_rows` from the measured unique missing keys instead.
Multiplying by 128 gives logical payload bytes, not physical UVM traffic.

The qualification included exact full vector outputs, pre-call masks,
resident uniqueness, batch scores, eviction, workspace charges and the
host budget. Five seeded processes checked full-bucket hit protection and
lower-score rejection. Pipeline memcheck and synccheck each passed once.
The initial qualification without the required test seed failed and supplied
no accepted samples. The corrected qualification includes seed 42 once.
This evidence covers the benchmark configuration. Full-library sanitizer
coverage remains a separate question.

## Mixed admission

[Per-seed comparisons](admission.csv) and [cell summaries](admission-cells.csv)
cover 12 mixed settings with four fixed policies and five process groups per
setting, 240 measured processes in total. Each worker makes 200 calls with
four rotating buffers. Reader/updater/inserter proportions are 8/1/1,
4/5/1 and 4/2/4. Read quantiles use nearest ranks on the pooled calls in
each process. The rate counts all requested keys divided by the longest
worker loop. The original seed plus worker index initialization can repeat
some per-worker streams across adjacent seeds. Do not interpret individual
calls or all worker streams as independent observations.

| Read p99 reference | Settings improved | Settings worse | Worst time ratio |
| --- | ---: | ---: | ---: |
| Original group lock | 4 | 8 | 2.094 |
| Read/write lock | 0 | 12 | 2.458 |
| FIFO | 6 | 6 | 1.039 |

The bounded cohort candidate does not justify a universal default change.
The [stage diagnostics](admission-diagnostics.csv) are instrumented, one
process per policy and workload point. For each role, the tail comprises
the p99 rank and all slower calls. The device interval includes launch and
synchronization. Diagnostic processes are excluded from the service comparisons.

[Separate FIFO controls](fifo-controls.csv) retain five seed pairs per
configuration, including four update-only settings. The prod-fair and
prod-legacy rows share a separate layout and must not be pooled with the
pinned rows. On that layout, the 20-worker update-heavy p99 ratios were
0.179 and 0.154 at 64 Ki and 1 Mi keys, while p50 ratios exceeded two.
[Retention checks](fifo-retention.csv) include all six geometry/policy
settings, five seed pairs each. Dual LRU lost an average of 1.6 hits
per 8,192 queries. The FIFO data support no improvement in cache quality.
Only corrected builds with verified source identity contributed results.
