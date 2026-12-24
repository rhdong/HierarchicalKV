# Paired cache-service and admission experiments

The two experiments use separate builds. Neither changes the repository's
default cache or lock policy. [Measured results and limitations](results/README.md)
include losses, independent seed counts and validation scope.

| Experiment | Code under test | Comparison |
| --- | --- | --- |
| Full-return service | `89ae69c1` plus a fixed, single-bucket CUB adapter | Same-core C8 and native HugeCTR with overlapped return |
| Mixed admission | `c7917583` headers and `14a7e4e5` drivers | Bounded cohorts, original group lock, read/write lock and FIFO |
| Ordinary low-load lookup | [Existing audited driver](../ae1_unified/micro-audit) | [Full-vector lookup including gather](../ae1_unified/results-20261221/LOOKUP.md) |

The lookup experiment already includes the audited version of the low-load
microbenchmark. Its original and audited source hashes are in the
[manifest](../ae1_unified/micro-audit/source-manifest.json). The manifest
describes source preparation. The linked results cover the subsequent GPU runs.
The C8 service bypasses ordinary find, so the lookup ratio is not a service gain.

## Setup

Run from the repository root. Use Python 3.10 or later with assertions enabled,
GNU patch, Git, a C++17 compiler, CUDA 13.0 and an exclusive H100 NVL for
measurements. Keep the same absolute build and source paths during execution.
Choose a fresh scratch directory and point `GTEST` to the GoogleTest source
directory containing `src/gtest-all.cc` and `include/gtest/gtest.h`. The
reference GoogleTest commit is `0e0d9feefab1b51aaab9dfd70132e93c0b6964e5`.

```bash
set -euo pipefail
B="$PWD/benchmark/revision2318"
P="$B/solutions/paired"
D="$B/solutions/ae1_unified/driver"
CORE=89ae69c1b0ea5de1e369113499f89f22c5f422fb
: "${SCRATCH:?choose an empty directory outside the checkout}" "${GTEST:?GoogleTest source}"
mkdir -p "$SCRATCH"
SCRATCH=$(realpath "$SCRATCH")
git cat-file -e "$CORE^{commit}"
git cat-file -e c79175830d5110b0d76868dc465ee0415ba080e4^{commit}
git cat-file -e 14a7e4e547850d1e19153a3e465471ae4869ec69^{commit}
python3 -B "$P/test_replay.py"
python3 -B "$P/check_results.py"
```

A shallow clone may lack the core objects. Obtain the full history containing
the reviewed core and its ancestors before building. The checked-in patch
sets are input artifacts. Apply them only through the preparation commands.
The preparation step verifies both the original files and the patched files
against `overlay-hashes.json`.

## Service

Use the same runtime as the [combined driver](../ae1_unified/driver/README.md):
Python with NumPy 2.2.6, torch 2.7.0+cu126 and fbgemm-gpu 1.2.0+cu126.
Set `HUGECTR` to the HugeCTR checkout at
`61b4d539aa7044e9021896f0485be1a6697f4f44`. The existing builder verifies
the vendor files and creates a private overlay.

```bash
python3 -B "$D/build.py" --core-repo "$PWD" --combined-core-sha "$CORE" \
  --revision-root "$B" --candidate-options-json "$P/ae1/options.json" \
  --hugectr-source "$HUGECTR" --gtest-source "$GTEST" --out "$SCRATCH/controls"
python3 -B "$P/prepare.py" --out "$SCRATCH/service" service --controls "$SCRATCH/controls"
```

On the allocated device, set `CUDA_VISIBLE_DEVICES` to its GPU UUID. Put
`compute-sanitizer` on PATH. Clear inherited GoogleTest and sanitizer overrides.

```bash
python3 -B "$P/run_service.py" --build "$SCRATCH/service" --out "$SCRATCH/service-results"
```

The launcher checks the pipeline with memcheck and synccheck, runs five
seeded pipeline and protection tests, then runs the fused regression. It
qualifies the candidate and controls with seed 42 before measuring seeds
43–46. Each seed contributes once. It preserves the full 26 MiB CPU return
and checks pre-call masks, exact scores, unique residents, eviction and budget.
A partial run cannot qualify a complete matrix. Inspect the per-command logs,
`pairs.json`, `logical-work.json` and `status.json`.

## Mixed admission

See the [packed-probe comparison](ae2/packed.md) for a separate five-arm run
that isolates the probe change and compares matched and original RW policies.

```bash
python3 -B "$P/prepare.py" --out "$SCRATCH/admission" admission \
  --core-repo "$PWD" --gtest-source "$GTEST"
python3 -B "$P/run_admission.py" --build "$SCRATCH/admission" --out "$SCRATCH/mixed-results"
```

The build includes the complete-vector API check, both admission fixtures
and separate diagnostic builds. The FIFO overlay here enables tickets by
default in its private headers. Do not substitute the earlier opt-in
`solutions/fair/fair.patch` without changing the build contract.

The pilot uses seed 42 for the update-heavy and insert-heavy 20-worker
configurations at both batch sizes. The original protocol proceeds if a
pilot read p99 improves over either FIFO or the original lock in any of
these settings. The pilot observations are reused exactly once. The full
run keeps all four policies, both batch sizes, both worker counts and all
three mixes. Inspect `pilot.json`, `diagnostics.json`, `pairs.csv` and
`cells.json`. Diagnostic timings never enter the performance ratios.

[Supplementary FIFO controls](ae2/README.md) describe the separate
same-layout comparison and the retention regression.
