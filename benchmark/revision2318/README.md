# HKV cache experiments

[Paired service and admission experiments](solutions/paired/README.md) cover
fixed batch coalescing, admission policies and the audited low-load lookup.
The isolated overlays use their own pinned source revisions.

The revision branch keeps the original paper branch history. Its older library
headers differ from the version used for the first comparison. The build script
extracts only the pinned library headers and benchmark utility from
`c79175830d5110b0d76868dc465ee0415ba080e4` to avoid mixing implementations.
Use a full Git checkout. If needed, fetch that commit from the upstream
NVIDIA-Merlin/HierarchicalKV repository first.

From the repository root, select a new output directory for each build.

```bash
bash benchmark/revision2318/build.sh build-revision
build-revision/cpu_oracle
build-revision/cpu_oracle_e19
build-revision/fa_reference
```

For CPU checks only, append `--cpu-only` to the build invocation. Keep assertions
enabled. The CPU probes check repeated keys and a small fully associative
reference. They do not model device clock order. The GPU clients target
H100 NVL with C++17 and CUDA 13.0. Set `NVCC` to select the compiler.

Run the following examples individually on an idle device.

```bash
build-revision/gpu_pilot
build-revision/ae3_manybucket single counter 42
build-revision/ae3_manybucket dual counter 42
build-revision/concurrency_revision_full 4096 8 read 24
```

For the paired mode comparison, alternate single and dual order across seeds
42–46. Run `counter` and `lru` separately. The counter uses logical write order,
while device LRU assigns its own timestamps. The original read stream uses a
single shared seed. The segmented service timer includes preparation,
transfers and synchronization. Counter mode also copies outcomes back.
Separate those costs before attributing a difference to a GPU kernel.

The mixed driver takes batch size, worker count, dominant role
(`read`, `update` or `insert`) and batches per worker. It assigns one worker
to each secondary role. Use at least four workers. Compare actual operation
counts, including the effect of changing the worker mix. A small number of
read batches cannot establish a stable p99.

The native cache pilot uses Python with torch 2.7.0+cu126 and fbgemm-gpu 1.2.0.
Run from the build directory so the Python client can find `libhkv2318.so`.

```bash
cd build-revision
python3 ../benchmark/revision2318/ae1_native_pilot.py tbe
python3 ../benchmark/revision2318/ae1_native_pilot.py hkv
```

These two pilots check full outputs under misses and evictions. They differ in
backing storage and hit refresh. Equal cache rows cannot establish equal peak
memory. The pilots do not support a performance ranking. Report limitations,
negative results and failed checks alongside successful runs.

The revision adds three admission drivers. `ae1_readthrough.py` shares native
managed backing between arms, resets it to CPU before each batch, and refreshes
HKV hits through a post-find upsert. Both caches are allocated in each process;
one is inactive. This mirrors persistent allocations but differs from standalone
provisioning. Native associativity, refresh ordering and unbounded native transient
allocation remain disclosed; the driver does not admit a fair speed ranking.

`concurrency_formal` accepts batch, threads, dominant role, batches per worker,
`triple|rw`, and seed. Threads must be a multiple of four. Dominant and secondary
roles scale as 2:1:1. The R/W control holds an external reader/writer lock through
stream completion, with internal API locking disabled. The triple-group arm uses
the pinned library's native locking. Both verify every read and perform a full
quiescent export/find roundtrip. These finite checks do not establish complete
linearizability or starvation freedom. Tail sample counts must accompany p99.

`ae3_tradeoff` accepts mode, policy, write seed, query seed, and bucket slots
(128 or 256; dual requires 128). It adds an independent query seed, device stream
event time, API plus synchronization time, pinned-backing miss service and full
CPU output checks. The fully associative reference uses last logical write order,
not native device-clock order. Query service reads a frozen cache without filling
misses. Stream events include in-stream lock work and launch gaps; they are not
isolated pure-kernel timings. A CPU quality-only random two-choice control uses GPU-generated native hashes; its timing is not compared with GPU implementations. Complete transient physical memory accounting remains open.

`ae1_readthrough.py --dedup` additionally tests GPU batch deduplication and
complete-output expansion, with the verified unique-key dispatch enabled. Stage markers on stderr separate import, each service
call and final native-object hashing. A process timeout remains a failure, with
its exact last stage retained.

`build_cuco.sh OUT CUCO_SOURCE CCCL_SOURCE` builds the optional dictionary
adapter using explicitly selected dependency trees. It records their Git SHAs.
The adapter removes the historical CPU index conversion, reports separate device
lookup and gather phases, and verifies actual capacity, occupancy, every hit mask
and full returned hit vector. Pass a load factor below 1, optional query seed and
`mixed` for 25% known misses. The combined figure sums two synchronized device
phases; it is not a complete CPU-return service time. One process is one independent
run; warmups inside it do not increase independent N.

The mixed driver emits every per-worker latency observation after timing so
quantiles can be rechecked without treating within-process calls as independent
runs. Worker service times and realized hit counts remain part of each raw run.

`hybrid_return` is an optional large-memory correctness probe: 128 Mi slots,
dim192, 32 GiB vector HBM budget and a 96 GiB logical value capacity. It requires
at least 76 GiB available host memory before allocating the pinned tier. It
populates beyond capacity and admits the scaling observation only if actual
resident value bytes exceed the queried physical GPU HBM size. It validates
complete CPU returns from three table regions and checks sampled value pointers
for host/device placement. This is neither a same-size pure-HBM speed comparison
nor a demonstration of heat-based placement. Run only as a named allocated job.

The AE1 memory probe records RSS before final identity hashing as well as the
whole-process peak. Hashing is streamed in bounded blocks. Older observations
that recorded RSS only after whole-file hashing keep their original scope.

`ae1_contract_reference.py WORKLOAD SEED` provides fully associative batch-LRU
and serial-LRU quality controls for the exact 128-batch AE1 request generator.
Match its emitted trace SHA256 against each GPU run before comparing counts.
Pre-call request misses and serial within-call misses are different metrics.
These CPU controls define explicit semantics; they are neither native set/hash
oracles nor hit-rate upper bounds, and add no independent GPU runs.

`ae1_batch_epoch.py` is a separate policy control. Its HKV arm requires `--dedup`
and uses `libhkv2318_epoch.so`: customized batch scores refresh existing hits
before any miss is admitted. The native arm checks its actual prefetch timestep.
Both arms validate every resident score against its last requested batch. Native
TBE associativity/hash/tie handling and HKV's corresponding choices still differ.
Keep this cohort separate from the native device-clock kLru prototype. Mirrored
inactive allocations and physical-peak limitations remain explicit.

`--common-condition` is an additional component control. Each fresh process runs
both engines on the whole trajectory before measurement, then resets both caches
and restores backing to CPU. Conditioning is rounded to the pinned core's
seven-call selection cadence. It measures current/high CUDA pool reservation,
Torch peaks including conditioning, and device memory snapshots. This exposes
and balances the default async-pool reservation that an inactive cache constructor
alone does not create. Report this conditioning separately from default native
behavior and retain hash/associativity/tie and physical-hard-bound limitations.
It is not an optimal standalone product provisioning claim.

Conditioning also executes export, mask and resident-score probes in both arms.
Their lazy code allocation must not be mistaken for service memory growth.
The earlier service-only conditioning cohort remains a separate result.

`concurrency_hot_correctness` is a separate correctness control with resident
shared reader keys. Writers own disjoint regions, the insert API upserts existing
keys, and readers wait for every writer's first completed update. Sixteen-call
round barriers force finite progress. Every read must hit an updated generation;
quiescent membership and the exact final generation of every key are checked.
This does not replace the fresh-ingestion performance matrix or prove safety for
multiple writers concurrently updating the same key. No performance conclusion
is taken from this coordinated control.

Review-specific extensions preserve the pinned product headers:

- `ae1_batch_epoch.py` accepts `--vocab`, `--cache-rows`, `--batch` and
  `--prefill-steps`. Uniform prefill calls are checked but excluded from the
  reported measurement segment; that segment must contain misses and evictions.
- `--standalone` releases the inactive native cache before constructing HKV,
  retains its managed backing, and requires positive prefill. It cannot be
  combined with mirrored common conditioning. Allocation endpoints and peaks
  remain measurements, not an exhaustive physical-memory bound.
- Standalone `--array-audit` checks every resident key and score with exact
  dense NumPy arrays, including uniqueness and eviction counts. This avoids
  constructing millions of Python objects per call; no score/output sampling
  replaces the checks and the timed service is unchanged.
- `--dual` uses only supported dual `find` and `insert_or_assign` operations.
  It refreshes scores after lookup; the single control protects hits before
  admitting misses. This ordering difference must remain explicit.
- `concurrency_formal` adds `paper_read`, `paper_update`, and `paper_insert`
  with exact F/U/I worker ratios 8/1/1, 4/5/1, and 4/2/4, using multiples of ten
  workers. `read_only`, `update_only`, and `insert_only` accept one worker.
  Large batches increase capacity to at least four batches, maintaining the
  original target load and unique keys within resident-key calls.
- `lock_review` records host admission, release submission, device completion,
  and stream spans. Optional finite saturation and priority reversal test
  bounded progress; stream spans include submission gaps, and completion is
  not a proof of unconditional progress or fairness.

`prepare_review_variant.py VARIANT OUTPUT` extracts the pinned core into a new
directory and records every experimental edit and file hash. `baseline` is
unchanged. `random_full_pair` changes only the full-pair bucket decision to a
hash-derived pseudorandom choice, retaining both score scans and the global
admission test. It is a mechanism control, not an optimized random-cache speed
baseline. `force_low` and `force_high` replace only the selector's load input
to select legal width-dependent TLP or pipeline paths. `gate_off` disables only
score-based refusal guards in single-bucket upsert kernels.

Compile `score_gate_review.cu` once against the baseline and once against the
gate-off overlay with `-DHKV2318_GATE_OFF=1`. Run each as
`score_gate_review SEED INPUT_DUMP`. It validates the complete initial LFU
state, replays identical low-score burst inputs, reconciles eviction/refusal
outcomes, and checks final scores, hot-key loss, and complete old/shifted query
returns. Compare input-dump SHA256 values before interpreting the paired runs.
Cold query timings are diagnostic and carry no throughput claim. Always report
overlay results separately from the pinned product, including the edit manifest.

The large-cache array audit writes metadata directly to mapped host buffers via
an untimed read-only traversal of the pinned table. It checks the traversal
count against table size. Cache-sized value export buffers are not allocated
in this mode. This avoids charging HKV for an unused audit value array; every
resident score, uniqueness and complete service return is still checked.

The revised concurrency driver copies validation results into pinned host
buffers on the caller's stream and waits for every worker to finish before any
buffer cleanup. The earlier default-stream validation cohort is retained
separately: its observation/cleanup synchronization can interfere with other
workers and cannot establish an isolated library tail-latency claim.

`ae3_collision` provides only the reviewer-requested ordinary/forced-hot-set
example, with single128/dual128/single256 and an exact latest-score reference.
Queries carry a fixed row ID to the same compact mapped backing in each arm;
this avoids allocating backing indexed by large adversarial hash keys. No
physical PCIe-byte or serial-write throughput claim follows from this example.

`hugectr_bridge.cu` builds against the unmodified HugeCTR `gpu_cache` module.
Compile it with `-DLIBCUDACXX_VERSION` and the pinned module's `include` and
`src` directories in the include path. `ae1_hugectr.py` uses native Query hit
refresh, device miss gather and native Replace, then checks full CPU returns
and the pre-call hit mask against native Dump. Public score counters are not
available, so it explicitly reports no resident-score-equivalence oracle.
Archive the vendor source commit, files, compile flags and loaded ELF hash.

`selector_review DIM LOAD BATCH SEED OFFSET TRIALS INPUT_DUMP` covers only the
32-byte value boundary and the .95/.98 load thresholds. Build once against the
pinned baseline and against `force_low`/`force_high` overlays. Its initial
resident set is balanced and checked at the requested actual occupancy; fresh
inputs are recorded for paired SHA256 comparison. Stream spans include host
and lock gaps and are not pure-kernel timings. Optional OFFSET128 shifts table
allocator device bases while preserving128-byte alignment; this is placement
sensitivity, not proof of atomic-unit partition imbalance. Detailed insertion
outcomes remain null; final offered-key survivors are labeled separately.

`lock_review ... queued_release ...` specifically queues native read unlock
behind bounded caller-stream work before admitting updater acquires. A bounded
observer records predecessor/release CUDA-event state and completed calls; a
process timeout is required externally. This distinguishes that dependency
order from the existing background-saturation test. Test completion does not
establish unconditional progress, and a timeout alone does not establish a
public-API deadlock without the event state and source ordering.

The LFU counterfactual uses public serial upsert plus a read-only key backcheck:
LFU is not accepted by the library's customized-policy outcome hook. Starting
from a full table and offering each new key once makes every observed admission
one eviction. Both arms replay identical inputs; the read-only observer does
not change LFU scores. This is a quality/admission mechanism experiment, not a
batched performance comparison, and all earlier hook-qualification failures
must remain separate.

Native service logs distinguish request misses, unique pre-call missing rows,
source-level gather payload bytes (when observable) and unknown physical backing
traffic. Requested payload is not a PCIe traffic counter. Per-call resident-set
loss is a lower bound on evictions, so churn followed by reinsertion is not
silently counted as zero hardware replacement work.

`policy_quality_review KIND POLICY WRITE_SEED QUERY_SEED INPUT_DUMP` provides
only the requested five-policy quality/reference control. `KIND` is `semantic`
(no eviction, exact LFU counters) or `quality` (capacity 16384, U/C=10,
sequential prefill, 5C Zipf-0.99 writes, 40960 frozen queries). Policies 0–4 are
LRU, LFU, epoch-LRU, epoch-LFU and customized monotonic scores. Logical epochs
advance every 128 requests (four in the semantic qualification); contiguous
unique segments preserve every occurrence and frequency increment. The common
fully associative write-LRU reference is not a universal upper bound for LFU.
Eviction-mode LFU counters are bounded by lifetime frequency, not asserted to
retain counts across evictions. Epoch-LFU retains low frequency bits across
epoch changes in the pinned implementation. Frozen queries do not change cache
membership. This diagnostic makes no throughput or original-scale reproduction
claim; input dumps must match across policies for each seed.

`cuco_rebuild_review LOAD SEED KNOWN_MISS` is built by `build_cuco.sh` with the
same explicitly supplied dependencies. It measures only requested headroom
controls (load 0.5/0.8), 524288 retained rows, 32-float values, batch 65536, four
generations and three clear/reinsert maintenance events, each separated by 32
queries. `KNOWN_MISS` selects all-hit (0) or 25% known misses (1). Retained sets
and immutable values are preselected; replacement selection and missing-value
fetch are excluded. Thus maintenance cost is a lower bound, not complete cache
service cost. Key lookup, gather and full CPU return are reported separately;
client-visible time includes a maintenance event on the first query after each
rebuild. Every retained key/index and every returned vector is checked.
The endpoint device-memory delta is not a transient peak; use a separate
allocation trace for that diagnostic. Neither this driver nor its profiler run
establishes a product ranking against HKV.

`build_baseline_work.sh OUT WARPCORE BGHT HELPERS KISS_RNG CCCL` builds the
three explicit-dependency `baseline_work_0/1/2` representative controls.
Each accepts `SEED INPUT_DUMP`: requested capacity 1048576, 524288 successfully
retained rows, batch 65536, float32 dimension 32, one warmup and 32 measured
all-hit queries. Every inserted key/value and complete query vector is checked.
WarpCore returns inline values; BGHT and BP2HT store indices and use a separate
GPU gather. CUDA-event lookup/inline-value and gather durations are distinct
from host-wall full CPU return (which includes event recording/synchronization).
Constructor capacity rounding is reported, and the full retained set is
backchecked. These non-evicting dictionary controls answer work-accounting
questions at one point; they do not reproduce the original full Figure 6 or
establish an equal-budget product/cache ranking. Endpoint memory is not a
transient peak; separate allocation traces are diagnostic only.

Additional bounded checks

* `public_lock_progress WORKERS PREDECESSOR_MS` submits a real find followed by
  disjoint one-key assigns on other streams. Check both value generations.
  The bounded predecessor delays the queued lookup. The reported block count
  is an occupancy-model limit. This test cannot establish global progress.
* Build the existing `hkv_bridge.cu` with `-DHKV2318_STAGE_EVENTS` to record
  completion events in the diagnostic path. The `--diagnostic-phases` option
  then queues all phases before polling the events. Do not rank its timings.
* Append `metadata` to the selector driver arguments for a placement control
  that changes only the aligned digest/key/score slab bases. In this mode
  both arms allocate the same padding. Each allocation contains one bucket
  of 128 slots. Validate the count of 2176-byte slabs and the address residues.
* For the online two-choice control, build the same batch-epoch bridge
  against the baseline and random_full_pair header sets produced by
  prepare_review_variant.py. Use identical prefill, traces and device budgets.
  Compare full CPU-return time and natural misses under the same service.

The optional third argument `single` to `public_lock_progress` limits the
predecessor to one block so the read can be acquired while the delay is still
pending. Record both pending events and the number of entered updaters before
interpreting a waiting window. The `--audit-duplicates` read-through diagnostic
checks exported keys against the table count, all resident values and per-call
hit masks. It does not replace the original uninstrumented failure record.
