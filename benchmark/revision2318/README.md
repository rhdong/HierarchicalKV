# HKV cache experiments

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
isolated pure-kernel timings. Random bucket selection and complete transient
physical memory accounting remain open controls.
