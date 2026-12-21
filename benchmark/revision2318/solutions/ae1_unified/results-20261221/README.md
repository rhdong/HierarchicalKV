# Combined-revision AE1 verification, 2026-12-21

The complete C8 service meets the Uniform throughput target, but AE1 does not
have an all-favorable result. The single path still loses on Zipf/shift, and
generic-core improvements do not account for the complete service gain.

These are uninstrumented H100 NVL service measurements with complete CPU
returns: 72 cells, five independent input seeds per cell, 360 actual service
processes. The successful current seed42 qualification contributes once;
seeds43–46 contribute 288 fresh processes. Candidate core is `89ae69c1`, which
includes cuco `0e33b337`; the fixed baseline is `c149d942`. The baseline is not
the older incorrect duplicate-key implementation.

Uniform ratios are paired geometric-mean throughputs, each at N=5:

| Working budget | Core / fixed baseline | C8 service / fixed baseline | C8 / fastest HugeCTR | Core pinned / matched HugeCTR serial |
| --- | ---: | ---: | ---: | ---: |
| 384 MiB | 1.129 | 2.508 | 1.143 | 0.878 |
| 512 MiB | 1.121 | 2.555 | 1.132 | 0.848 |

Thus the 50% target is met by the complete service, which includes fusion,
score preparation, output reuse and pinned overlap. It is not a 50% generic
core improvement. The optional low-load ordinary-find path is ineligible for
the original AE1 bucket counts; C8 also bypasses ordinary `find`.

All primary configurations remain visible below. Ratios use the fastest fixed
HugeCTR control among the three declared controls, selected by its mean across
all five seeds per workload/budget; it is `huge-overlap` in all six cells.
Values below one are retained losses, not discarded samples.

| Budget | Workload | HKV single C8 | HKV dual | Dual pinned control | Native TBE | TBE pinned control |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 384 MiB | Uniform | 1.143 | 0.414 | 0.618 | 0.333 | 0.644 |
| 384 MiB | Zipf | 0.411 | 1.685 | 2.833 | 1.120 | 2.709 |
| 384 MiB | Shift | 0.407 | 1.685 | 2.821 | 1.138 | 2.711 |
| 512 MiB | Uniform | 1.132 | 0.393 | 0.600 | 0.319 | 0.620 |
| 512 MiB | Zipf | 0.414 | 1.728 | 2.932 | 1.315 | 2.744 |
| 512 MiB | Shift | 0.412 | 1.706 | 2.869 | 1.191 | 2.693 |

The two HKV configurations show complementary results; selecting a winner per
workload is not evidence for an evaluated automatic switching policy.

[service-summary.csv](service-summary.csv) retains all 72 primary/component/
control rows, absolute 64-batch totals and per-batch means. The six-cell
[paired-metrics.csv](paired-metrics.csv) also reports core-only and matched
serial comparisons. Its baseline ratios divide two ratios with the same
paired fixed control; this exactly cancels that control in log space.
[protocol.json](protocol.json) records the original traces and working-budget
contract; these budgets are distinct from full process/device peak residency.

[provenance.json](provenance.json) binds the measured source, ELF hashes and
verified raw archive. The published `driver/domain.py` differs only by EOF
whitespace from the measured file; both hashes and identical-AST normalization
are recorded. No executable logic changed for this result delivery.

The service-domain numerical, score, mask, uniqueness and budget gates passed.
Full-library sanitizer qualification remains false; see
[VALIDATION.md](../VALIDATION.md). Neither this result nor a local source review
establishes merge readiness or adoption into the submitted manuscript.

The separately bounded ordinary-find measurements and all regression groups
are in [LOOKUP.md](LOOKUP.md); they are not complete-service timings.
