# Opt-in Uniform cache service

This experiment composes the reviewed generic HKV core with the C8 service
overlay. It is independent of the default paper build and does not modify the
checkout's `include/` tree. `build.py` archives immutable core commits into a new
output directory, then injects only one fused kernel and three additional methods
into the overlay copy. Existing generic kernels and methods remain byte intact.
Changed anchors, missing generic fast division, a repeated overlay, and source
hash mismatches fail the build.

The measured boundary remains Python `service_s`: all original requests, score
updates, miss fetches, cache commits, complete CPU value return, and completion
synchronization. Trace construction, the original CPU backing prefetch, prefill,
and resident audits remain outside that boundary. The pipeline overlaps D2H with
cache commits and waits for both before returning.

## Build and run

Use Python 3.10+, NumPy, PyTorch `2.7.0+cu126`, FBGEMM GPU `1.2.0+cu126`, CUDA 13,
and GoogleTest source. Drivers retain the original H100 NVL hardware assertion;
`--arch` changes compilation only and does not broaden the qualified hardware.
FBGEMM allocates the common managed backing; it is never the HugeCTR query engine.
Both services delete the inactive carrier cache before constructing the measured
cache. The shared carrier/config/audit modules are imported from `revision2318/`
and checked against the frozen hashes in `manifest.json`.

Supply a HugeCTR source root with `gpu_cache/include` and `gpu_cache/src` whose
five compiled files match `manifest.json`. The files retain their upstream Apache
2.0 notices. The build verifies and privately copies those files; it never edits
them. The historical archive did not record an upstream HugeCTR commit, so this
package pins exact source-file hashes rather than claiming a vendor commit.

From the paper checkout root, with `core_repo`, `reviewed_core`, `hugectr_source`,
`gtest_source`, `build`, and `results` set to your paths/commit:

```bash
solution="$PWD/benchmark/revision2318/solutions/uniform"
python3 "$solution/build.py" \
  --core-repo "$core_repo" --core-revision "$reviewed_core" \
  --hugectr-source "$hugectr_source" --gtest-source "$gtest_source" \
  --nvcc /usr/local/cuda-13/bin/nvcc --out "$build"
python3 "$solution/run.py" --build "$build" --out "$results" --mode all
```

Use new build and result directories. `--prepare-only` verifies the inputs,
extracts core trees, and applies the overlay without invoking a compiler.
The reviewed default core pin in `manifest.json` is
`1bc7657b9f25a23c0b460513e943e89f30f2481d`; an explicit `--core-revision`
override always resolves to a commit and is recorded in `build.json`.
The fixed baseline is `c149d942c7c8b8df061997471db2a5fca0da14dd`.
Compiler scratch and logs stay inside the supplied build output.

`run.py --mode validate` runs the retained nine fused/fallback tests and the
actual-library pipeline oracle in separate processes for each seed 42–46. These
seeds alter generated inputs; the runner requires five distinct pipeline input
signatures per engine. Add `--sanitizers` for memcheck and synccheck of both
executables, each with an error exit code. The upstream full library suite is a
separate core delivery gate; this runner does not claim it ran that suite.

Construction cleanup has a separate CPU-only check, included in `build.py` and
replayed by validation. It compiles the actual adapter struct definitions against
fake CUDA operations, forces each acquisition to fail, and checks exact cleanup,
automatic base/member unwind, unchanged exceptions and successful destruction.
All 22 constructor cases, 16 transactional buffer-growth cases, and 12 audit
allocation/mapping cases must pass. They check rollback, preserved prior buffers
and capacity, successful retry, reuse without allocation, and complete audit
publication. Five independently deleted cleanup calls must fail the checks.
Run it independently without CUDA or a GPU:

```bash
python3 "$solution/tests/check_resource_unwind.py" --out "$resource_test_out"
```

`run.py --mode measure` runs 70 fresh timed processes: five seeds, two budgets,
and the seven controls below. Each child keeps its own stdout/stderr, every arm
passes `check_budget.py`, and paired full/measured trace hashes must match.
`summary.json` records independent N=5, per-batch mean time, paired throughput
geometric means, and the canonical actual GPU UUID. Raw process IDs, GPU UUIDs,
library hashes, full per-batch results, and command records remain available.

| Control | Core | Complete CPU return |
|---|---|---|
| `baseline` | fixed baseline | original pageable serial |
| `core` | reviewed generic improvements only | original pageable serial |
| `core-pinned` | reviewed generic improvements only | pinned serial |
| `c8` | reviewed core plus C8 fusion/epoch/miss overlay | pinned overlapping |
| `huge-serial` | true frozen HugeCTR Query/Replace | pinned serial |
| `huge-common-serial` | same HugeCTR source in common pipeline module | pinned serial |
| `huge-overlap` | same HugeCTR source in common pipeline module | pinned overlapping |

The historical prebuilt HugeCTR ELF is not redistributed. `huge-serial` rebuilds
the frozen native source; `huge-common-serial` runs its serial path in the module
that also provides the overlapping control. Compare `core` with `baseline` for
generic library effects. Compare `core-pinned` separately to expose the host
output policy. C8 measurements are complete-service results. The historical
C8 +67.9%/+71.4% throughput results (independent N=5 per budget) include generic
core changes, fusion, score preparation, pinned returns, and overlap; they are
not a main-library-only result. `historical_reference.json` records their source
hashes and paired ratios; this delivery needs its own rerun after the core pin.

## Fixed workload and assertions

All controls use 26 tables, vocabulary 262144/table, 8192 original requests/table,
FP32 vectors of dimension 32, 64 measured batches, raw duplicate requests, and
HKV `unique_key=false`. There is no batch deduplication or reduced return payload.

| Declared service budget | HKV rows/table | HugeCTR rows/table | Prefill batches |
|---|---:|---:|---:|
| 384 MiB | 61056 | 76800 | 19 |
| 512 MiB | 96384 | 112384 | 28 |

The original budget admission includes the specified allocator/pool/torch
charges, 2 MiB reserve, and 8 GiB host RSS bound. It is not an exhaustive physical
HBM transient bound or a globally optimal provisioning search.

The pipeline oracle checks the CPU output before any subsequent CUDA operation
can hide an early return. It checks FP32 bits including NaN payloads, signed zero,
infinities and subnormals; poisoned output buffers; pre-call hit masks; complete
prepared-score arrays; resident uniqueness; exact HKV resident scores; six tail
shapes; concurrent host callers; and cold mixed-miss batches. The retained fused
tests cover reserved-key poison rows and LFU/customized concurrent updates without
weakening their original assertions. HugeCTR uses its native 64-slot sets,
hash/ties and Query refresh/Replace policy. Its counters are opaque, so there is
no HugeCTR score-equivalence oracle.

## Service ownership and limits

Use this overlay only for the fixed K64/FP32/epoch-S64/HBM/128-slot service. Each
overlapping cache owns a host mutex, private copy stream, and output-ready event.
The mutex covers the complete transaction; the fused method's exclusive API
phase excludes vector writers while it reads vectors and updates hit scores.
The original key acquire/release protocol remains in use. D2H and upsert both
read the completed output; neither mutates that request buffer.

Keep request keys, score scratch, values, flags, backing, pinned CPU output, and
table storage disjoint and alive for the call. The backing must cover all valid
logical keys. Host callers must not mutate buffers during calls, even while
waiting on the service mutex. Metadata audits, clear, reserve/setup operations,
and destruction require quiescence. The exported C ABI is benchmark glue with
fixed types/dimension, not a supported public library interface. No performance
or type-generalization claim follows outside the fixed workload.
