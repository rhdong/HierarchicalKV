# Mixed requests with packed digest probes

The new probe shortens insert-heavy read tails with bounded admission held fixed. The original RW implementation still has lower read p99 in every setting. Keep both controls.

Use the [paired setup](../README.md#setup). From the repository root, in a fresh scratch directory, run

```bash
python3 -B "$P/ae2/check_packed_order.py"
python3 -B "$P/prepare.py" --out "$SCRATCH/probe" admission --packed \
  --core-repo "$PWD" --gtest-source "$GTEST"
python3 -B "$P/run_packed.py" --build "$SCRATCH/probe" --out "$SCRATCH/probe-results"
```

Use CUDA 13.0, an exclusive H100 NVL, and Compute Sanitizer on PATH. Only the exported headers change. The core is c7917583 and the drivers are from 14a7e4e5. Use the five arms together.

| Arm | Probe and admission | Updates |
|---|---|---|
| pack16 | Packed probe, bounded cohorts | Shared among updaters |
| cohort | Original probe, bounded cohorts | Shared among updaters |
| pack16rw | Packed probe, bounded cohorts | Exclusive |
| rw | Original probe, original admission | Exclusive |
| legacy | Original probe, original admission | Shared among updaters |

The TLPv2 specialization targets 64-byte FP32 rows, 128-slot buckets, uint64 keys and scores, and LRU. Each thread compares 16 digest bytes and packs four groups of candidate bits. Within each 4-byte group, hit candidates precede empty slots. Every candidate still requires full-key CAS. Four lanes stream the value through the existing two buffers. Key publication follows the tile barrier. The selector, exclusive insertion, API lock, device handoff and stream synchronization stay intact.

The benchmark retains four rotating input buffers, repaired write duplicates, 200 calls per worker and the same 12 cells. The complete-vector check keeps the runtime API lock on in both builds. The compiler flag USE_RW_LOCK selects exclusive updates in the RW build. Passing the runtime rw argument to that check would instead select external serialization. The timing driver and the validation driver are distinct.

## Measurements

[Role data](../results/packed-roles.csv) and [paired ratios](../results/packed-ratios.csv) cover 300 measurement processes. Each cell has five independent process groups, seeds 42–46. Adjacent seeds share some worker streams. Ratios divide pack16 by the named control within a seed, then use a geometric mean. Each role pools the 200 call times of each of its workers within a process. Lower p99 is better. Rate uses all calls divided by the longest worker loop. This process rate repeats on each role row. Tiny changes around parity do not establish a reliable advantage.

* Against cohort, read p99 fell in 10 of 12 settings. The four insert-heavy reductions were 4.9% to 12.4%. Both 1 Mi update-heavy cells rose about 0.4%.
* Against pack16rw, the 64 Ki update-heavy throughput ratios were 1.639× and 1.930× at 10 and 20 workers. At 1 Mi the ratios narrowed to 1.039× and 1.048× while updater p99 rose 15.0% and 16.9%.
* Against rw, read p99 ranged from 1.201× to 2.531×. Against legacy, read p99 improved in only 3 of 12 settings. In the 1 Mi read-heavy cell at 10 workers, updater p99 reached 5.563× legacy across five pairs. Each pair regressed. These original controls differ in admission as well as probing.

The screen used three seeds and separate processes. The complete matrix used fresh processes but reused three seed values. No per-cell selection. Correctness coverage includes six lock cases repeated three times in one process, 18 complete-vector processes and six boundary processes. Memcheck and synccheck each covered one packed boundary run. Those checks do not establish starvation freedom or library-wide safety. The lock fixtures inspect private state to establish waiter arrival. The default library and the manuscript are unchanged.
