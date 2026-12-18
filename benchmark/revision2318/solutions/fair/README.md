# FIFO host admission for mixed requests

This optional experiment targets the pinned HKV core. Define
`MERLIN_FIFO_ADMISSION` consistently across every translation unit in one
executable. The option adds two host counters per table and changes its layout.
Leave it undefined for the original policy.

A caller takes one ticket before reserving its role. Once it has reserved that
role it passes the turn before launching the device acquisition. Compatible
callers may overlap. Incompatible callers wait for existing holders to drain
without allowing newer requests to extend the current group. Exits never take
tickets. Device counters and caller-stream releases are unchanged.

FIFO applies to host reservation in ticket order only. It assumes nonrecursive
calls, a schedulable queue head, finite holders and no circular stream
dependencies. A descheduled head can stall later callers. Smaller groups can
reduce throughput. There is no time bound or device completion order guarantee.

## Build

Run from the checkout root with `out` set to a fresh build directory.
Use CUDA 13 with an SM 90 target.

```bash
set -euo pipefail
patches="$PWD/benchmark/revision2318/solutions/fair"
core=c79175830d5110b0d76868dc465ee0415ba080e4
mkdir "${out:?set out to a new build directory}"
out=$(cd "$out" && pwd)
git archive "$core" include benchmark/benchmark_util.cuh tests/group_lock_test.cc.cu |
  tar xf - -C "$out"
(cd "$out" && git apply "$patches/fair.patch")
flags=(-std=c++17 -O3 -arch=sm_90 -Xcompiler=-pthread -I"$out/include" -I"$out/benchmark")
nvcc "${flags[@]}" -DMERLIN_FIFO_ADMISSION benchmark/revision2318/exp3e_review.cu -o "$out/fair"
"$out/fair" 1048576 20 update 43
```

## Focused test

After building the benchmark, apply `test.patch` to the same extracted tree.
It adds test-only notifications after taking a ticket and while waiting for
the turn. Build the group lock suite separately from the benchmark. Supply
`gtest` pointing to a GoogleTest source directory containing `src/gtest-all.cc`.

```bash
(cd "$out" && git apply "$patches/test.patch")
g++ -std=c++17 -O1 -pthread -I"$gtest/include" -I"$gtest" -c "$gtest/src/gtest-all.cc" -o "$out/gtest.o"
g++ -std=c++17 -O1 -pthread -I"$gtest/include" -I"$gtest" -c "$gtest/src/gtest_main.cc" -o "$out/main.o"
suite=(-I"$gtest/include" "$out/tests/group_lock_test.cc.cu" "$out/gtest.o" "$out/main.o")
nvcc "${flags[@]}" "${suite[@]}" -o "$out/base-test"
nvcc "${flags[@]}" -DMERLIN_FIFO_ADMISSION "${suite[@]}" -o "$out/fair-test"
timeout 60 "$out/fair-test" --gtest_filter='GroupSharedMutexTest.WaitingIncompatibleRolePrecedesLaterArrivals:GroupSharedMutexTest.NonBlockingPhasePublicationAndReleaseSequences'
```

For the negative control run `base-test` with only the filter
`GroupSharedMutexTest.WaitingIncompatibleRolePrecedesLaterArrivals`. Under
the original policy a later compatible request overtakes an earlier waiting
incompatible request. Expect the order assertions to fail. A timeout or CUDA
error is inconclusive.
