# Private combined-core AE1 evaluation preparation

This private driver requires an explicit reviewed combined-core SHA and fresh
qualification before measurement. Runtime status and failures are retained in
the selected output directory; prior Uniform results do not qualify a new source.

This directory privately snapshots the existing Uniform build/injection/CUDA/
oracle helpers. Shared `revision2318` modules remain external and unchanged;
their exact hashes are checked by the build and runner. `upstream-sources.json`
records snapshot origins; `native-budget-protocol.json` is an exact copy of the
owner-specified frozen protocol. No product kernel algorithm was added.

The original logical trace generators, seed consumption (including the initial
uniform draw before Zipf selection), exponent 0.99, half-trace shift, separate
uniform-prefill RNG, scores, dimensions, rows, and timing exclusions are retained.
Workload only generates input; it does not choose a kernel, cache policy, tile,
capacity, return policy, or backend configuration.

| Primary arm | Execution and semantics |
|---|---|
| `single` | C8 fused score/miss service; all raw requests; `unique_key=false`; complete per-request score scratch; reused pinned full D2H overlapping all-request upsert; both complete before return |
| `dual` | Original timed sorted unique+inverse expansion; native MEMORY_MODE find, miss gather, unique upsert; post-lookup batch-epoch refresh; original allocating `.cpu()` full return |
| `tbe` | Actual FBGEMM `native(native_keys, offsets)` queries; native LRU/timestep/resident states; original allocating `.cpu()` full return; not merely a backing carrier |
| `huge-overlap` | Frozen true HugeCTR native Query/miss fetch/Replace; complete pinned D2H overlapped with Replace, completion before return |

Primary matrix: two budgets × three distributions × four arms × five distinct
process seeds = **120 independent measurement samples**, after fresh qualification.
The original allocating TBE/dual variants remain primary, preserving their
historical output route. Additional matched output controls are separate:

| Matched native control | Output change only; query/policy unchanged |
|---|---|
| `tbe-pinned` | Actual native TBE query, complete FP32 n×32 output to one reused pinned CPU buffer, serial completion |
| `dual-pinned` | Same timed sorted unique+inverse, native dual post-lookup score policy and original-request restoration, complete n×32 output to one reused pinned CPU buffer, serial completion |

Default `--controls strong` adds both matched controls plus serial/common-serial
HugeCTR controls: **240 total independent service samples**. `--controls huge`
retains only the three HugeCTR variants (180 total); it does not qualify a claim
of matched native output controls against TBE/dual. `--controls all` adds the
three baseline/core/output components as well (330 total); all additional arms
are separately labeled component/control. `none` is primary-only (120), not a
strong-native comparison. Matching pinned/reused output removes that host-policy
difference; it does not make native eviction policies or overlap capabilities
identical. Strong-native comparison claims require both matched native controls
and all three HugeCTR variants to pass their fresh full-cell qualification and
N=5 measurement gates; the result records the actual selected control set.

After the final cuco commit is reviewed, optional `--candidate-options-json` on
the build accepts `{ "core_revision": "<final SHA>", "source_contract": "<reviewed final predicate/source reference>", "fields": { "<final boolean option name>": true } }`.
No tentative option name is hardcoded. Requested fields must exist as boolean
members in the archived final `HashTableOptions`; their declarations and request
are recorded. Only an additional `core_optin` module receives assignments through
a private compile guard; the old baseline never references absent fields, and
default candidate/C8 modules retain final-source defaults. With `--controls all`,
the requested opt-in gets a distinct `single-core-optin` component (30 additional
samples, 360 total). All source/header snapshots still come from the final core,
not an old replacement header.

Each HKV record reports compiled requests, actual ordinary-find call/bypass,
table mode/capacity/stream, and per-batch prior occupancy. **C8 bypasses ordinary
find**; request flags and service gains never prove that cuco's specialization
executed. Specialized dispatch stays explicitly unverified until final predicate
and launch evidence are reviewed. Unsupported geometry/quotas are never changed
to make a requested optimization applicable. The separate cuco/core test target
inventory must be regenerated from the final source, not hardcoded to the old
21 targets or any old case count.
Final-source review must also verify that any option-created device/pinned/cache
allocation is represented in the existing allocator/pool budget fields. If a
new direct allocation bypasses them, the exact field/charge must be added before
qualification; no zero-cost assumption or quota adjustment is authorized here.

Two interface repairs were necessary in these private copies:

- Existing `epoch_readthrough` unconditionally passed `unique_key=false` to
  upsert even in MEMORY_MODE, whose public API requires unique input. It now
  passes `cache.dual`; domain checks require timed dedup+inverse for dual. The
  single path still passes false and no dual pre-admission refresh is invented.
- The Uniform driver sized reused CPU output from the HKV-only device buffer,
  whose length is zero in standalone TBE. The private generalized driver sizes
  any reused output from original `n`; primary TBE/dual retain their original
  allocating `.cpu()` return. Reporting uses the actual full returned tensor.

Canonical TBE output follows the unchanged `PoolingMode.NONE`/FP32 configuration
in `revision2318/native_adapter/embedding_config.py`; the original complete
native equality oracle already requires one n×32 row set in original order. This
preparation does **not** assert that the new candidate has run. Before Python's
full D2H, descriptor guards check the actual native tensor's n×32 shape, FP32
dtype, CUDA device and row-major strides, rather than just its element count.
Dual still applies both value and mask `index_select(..., inverse)` before that
copy, checks the full-length inverse descriptor, and independently reconstructs
the original key sequence in its outside-timing CPU audit. No reshape/flatten or
new GPU transform is inserted to force a layout to pass; a mismatch fails the
new candidate's full 64-batch qualification. GPU/CPU output layouts, actual
pinning, reuse and complete bytes are recorded. Timed descriptor checks add no
GPU work; all original timed operations/boundaries and all original correctness
assertions remain, with new layout/inverse guards layered on top.

All existing numerical, bitwise full-return, HKV native-mask, exact score,
uniqueness, reserved/poison, pipeline, concurrency, and sanitizer checks remain.
Only old Uniform/single eligibility guards were replaced with explicit backend
and input-domain guards in `domain.py`. Native TBE's original pre-call miss mask
comes from quiescent prior resident membership; it has no newly invented native
per-request hit-mask API. HugeCTR still has opaque native scores; policies,
associativity, hash/ties and slot counts remain different and are disclosed.

Build later on the authorized lease-scoped runtime filesystem, with adequate
space, a supported H100 NVL environment, the final source commit and dependencies:

```bash
python build.py --combined-core-sha "$final_core_sha" --core-repo "$core_repo" \
  --revision-root "$revision_root" --hugectr-source "$huge_source" \
  --gtest-source "$gtest_source" --out "$build"
python run.py qualify --combined-core-sha "$final_core_sha" --build "$build" \
  --revision-root "$revision_root" --out "$qualification" --controls all
python run.py measure --combined-core-sha "$final_core_sha" --build "$build" \
  --revision-root "$revision_root" --qualification "$qualification" \
  --out "$measurements" --controls all
```

There is no implicit qualified SHA, GPU allocation, installation, or background
job. `qualify` first executes the unchanged overlay pipeline/fused/resource
oracles, five input seeds and memcheck/synccheck, then performs full seed-42
replays for every selected new domain cell with every audit/budget guard active.
`qualify` does not publish a ranking. `measure` requires that fresh receipt,
exactly matching source/build hashes and covered cells, on the same actual
physical GPU; it retains each genuine seed42 replay as sample one and starts
only new independent seed43–46 processes. Original seed42 records/PIDs/timings
are copied unchanged, with explicit reuse provenance; they count once. The
parent's complete combined-core test/sanitizer/cuco gates remain additional
requirements and are not claimed by this service-only harness.

Each child has a timeout and retained stdout/stderr/exit/PID. Results verify actual
loaded native hashes, all source identities, full/measured trace pairing, physical
UUID, complete original CPU payload, 64-batch sums, all correctness/budget guards,
ongoing misses/evictions and five distinct actual seed traces. Every process's
own native resident state is audited. Negative performance is retained and
flagged in `summary.json`; the fixed fastest HugeCTR arm is selected separately
per workload/budget from all selected controls, never cherry-picked per seed.

The declared working-budget accounting, not exhaustive physical peak memory,
is used unchanged. Input/H2D, backing reset, prefill and audits stay excluded;
miss work, HKV score preparation, any dual dedup/inverse, cache commits, full CPU
return and completion stay timed. Shared carrier allocation is released for HKV
and HugeCTR; TBE actually retains and queries its own native cache.

Every HKV/TBE/HugeCTR process queries and records the actual Torch allocator
backend, allocator environment and logical device; anything except native on
logical device0 fails. Environment values are recorded, never silently changed.
The dual allowance is tied to the reviewed c6c7b694 service call graph and its
source-review hash. Using existing read-only epoch_pool_state, dual/dual-pinned
record setup, immediately after the first completed service timer, then immediately
after its first metadata/size observer. Setup and pre-observer counters must all
be zero; first observer high-water growth must be positive and <=32 MiB.
The setup counter precedes any size/export observer; common conditioning remains
forbidden. Nonzero setup/service state fails without trimming/resetting counters.
Raw phases survive in stderr on failures and in each successful JSON record;
run.py recomputes the proof before N=5 and writes dual-pool-proofs.json. The original
budget formula and DeviceCurrent charges remain intact; the new 8 MiB find view
is not this exception. These are source/static gates, not observed runtime proof.

CPU-only preparation check (stdlib only, no Torch import/build/GPU):
`python static_check.py --upstream-uniform /path/to/original/solutions/uniform --revision-root /path/to/unchanged/revision2318`.
