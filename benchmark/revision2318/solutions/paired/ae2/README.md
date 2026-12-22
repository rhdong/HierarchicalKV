# Admission controls

The main comparison uses the same frozen core for the legacy group lock,
read/write lock, FIFO and bounded cohorts. The host coordinator in the
cohort candidate picks the oldest waiting role and admits a finite snapshot
of that queue. Inserts obtain exclusive admission. New arrivals cannot
extend a group while an incompatible role waits.

The tests observe private queue or ticket state only to establish that
a waiter has arrived. They check ordering, exclusion and completed calls
separately. They assume schedulable threads, finite lock holders,
nonrecursive acquisition and no cycles between streams. They do not
establish a general starvation guarantee or a bound on waiting time.

## Same-layout FIFO comparison

This separate comparison uses the exported changes from `d1c18b9f` against
`4df0808e`. Both builds have the new layout. The legacy build disables
admission tickets. The compared configurations are 20 workers, update-heavy,
seeds 42 through 46, and batch sizes 65,536 and 1,048,576. Keep these rows
separate from the frozen-core measurements.

Run from the root after the [paired setup](../README.md). Apply the patch
only to a fresh exported tree. No changes to the checkout are required.

```bash
set -euo pipefail
L="$SCRATCH/layout-control"
mkdir "$L"
git archive 4df0808e4da4caf5cdd956ae22f5a926e83a1148 include \
    tests/group_lock_test.cc.cu benchmark/benchmark_util.cuh | tar xf - -C "$L"
patch --batch --fuzz=0 -d "$L" -p1 -i "$P/ae2/layout-control.patch"
for arm in prod-fair prod-legacy; do
  flags=()
  if [[ "$arm" == prod-legacy ]]; then flags=(-DMERLIN_LEGACY_UNFAIR_ADMISSION); fi
  nvcc -std=c++17 -O3 -arch=sm_90 -Xcompiler=-pthread \
    -I"$L/include" -I"$L/benchmark" "${flags[@]}" \
    "$B/exp3e_review.cu" -o "$L/$arm"
done
```

For each batch size and seed run `"$L/$arm" "$batch" 20 update "$seed"`.
Run the legacy build first for even seeds and the FIFO build first for
odd seeds. Preserve standard output, standard error and the exit code for
each process. Use the same read quantile and fingerprint checks as
`run_admission.py`. The fixture source belongs with the exported header.

## FIFO-only controls and retention

The pinned study uses the `legacy`, `fifo` and `rw` executables built by
`prepare.py admission`. In the archive, these appear as triple, fair and rw.
The mixed comparison covers the same 12 configurations as the cohort study.
The update-only control uses `only` with 1 and 10 workers. In each cell rotate
the three arms by seed modulo three, preserving all five observations.

The retention regression uses `ae3_tradeoff.cu`, the same compiler flags
and the legacy and FIFO private headers respectively. Run each geometry
(single, dual, wide) and policy (counter, lru) for seeds 42 through 46.
The positional arguments are geometry, policy, seed, query seed (seed plus
12303), and slots per bucket (256 for wide, 128 otherwise). Reverse order
on odd seeds. The six comparisons check complete outputs and report all
hit changes. They do not measure the new coalescing adapter.
