# AE1 complete cache-service replay

This capsule preserves the original AE1 trace, per-backend working budgets,
cache policies, score semantics and complete FP32 CPU return boundary. It adds
fresh full-domain qualification, matched pinned/reused output controls and an
independent post-timing mask/value oracle for the separate low-load lookup test.

The executable sources under `driver/` and `micro-audit/` are frozen experiment
snapshots. Build and qualification receipts, rather than this README, determine
whether a particular source/GPU/configuration has passed. Earlier Uniform
measurements do not qualify the generalized workload domain.

Use the exact reviewed combined HKV revision, the pinned HugeCTR source hashes,
the GoogleTest gitlink, and the unchanged `benchmark/revision2318` shared-source
hashes recorded by the builders. Run in an exclusively reserved H100 NVL scratch
workspace; put outputs, compiler scratch and writable caches there. The tested
runtime pins Torch 2.7.0+cu126, FBGEMM 1.2.0+cu126 and NumPy 2.2.6.

1. Build with `driver/build.py`; provide explicit `--core-repo`,
   `--combined-core-sha`, `--revision-root`, `--hugectr-source`,
   `--gtest-source` and a new `--out`. Add `--candidate-options-json` only for
   the separately labeled reviewed opt-in component.
2. Run `driver/run.py qualify --controls all`, then `measure --controls all`
   with the matching successful qualification directory. Keep all other
   required build/revision arguments identical. Qualification executes one full
   seed42 replay per selected cell; measurement reuses that genuine sample once
   and adds independent seeds43–46. All numerical, budget and trace gates apply.
3. The separate `micro-audit/` entrypoints retain the frozen lookup requests,
   three warmups and five timed inner iterations. New resident-set, complete
   mask and bitwise value checks execute after all timed events. Inner event
   iterations are not independent process samples. The native cuco executable
   stays frozen and receives the strict all-hit check at the original 25% point.

The micro scripts consume the recorded controlled-workspace layout: frozen
`candidate-core`/`before-cuco` headers, `final-native/versions.json`, input
manifests and the SHA-checked true-cuCo `perf/fig3` executable. Preserve those
inputs from the evaluation archive when replaying the scripts. The standalone
`audited-lookup.cu` source and its build flags remain available for source builds.

Report absolute service times and paired process-level ratios for every selected
cell. Distinguish the generic HKV core from C8 fusion/host-score preparation and
pinned overlap. Keep all negative, unsupported, failed and missing results.
Requested low-load flags do not prove dispatch: AE1's original bucket counts
are ineligible, and C8 bypasses ordinary `find`.

Detailed executable arguments and limits are in `driver/README.md`.

The combined-revision N=5 service results, retained losses and validation limits
are in [results-20261221](results-20261221/README.md) and
[VALIDATION.md](VALIDATION.md). Uniform complete-service gains include adapter
changes; they must not be attributed to the generic core alone.

## One-command H100 pipeline

`pipeline/pipeline.py` runs the whole replay for one explicit core commit:
CPU `static_check.py`, local `build.py` (CUDA 13.0, sm_90), a hash-manifested
package, one exclusive H100 NVL through a runner script (`h100-run.sh` from
the revision task; it owns allocation, leases, streaming and cleanup), then
`pipeline/analyze.py` on the harvested evidence. On the node,
`pipeline/node_run.sh` installs the pinned venv in the lease-scoped root and
runs `run.py qualify`, `run.py measure` and, if requested, `run.py diagnose`.

```bash
python3 pipeline/pipeline.py --core <commit> --single-mode overlay \
  --controls huge --order-policy rotate --seeds 42,43,44,45,46 \
  --diag-workloads zipf,uniform --diag-seeds 42 \
  --hugectr-source <HugeCTR root> --gtest-source <googletest/googletest> \
  --runner <h100-run.sh> --work <new dir> --task <name> --minutes 110
```

- `--single-mode overlay` injects the C8 fused methods (unchanged frozen
  bridge `overlap_constant.cu`). `--single-mode library` builds
  `driver/single_service.cu` against the unmodified core and calls
  `--library-read-method` (default `find_and_assign_scores_constant`) and
  `--library-upsert-method` (default `insert_or_assign`).
  `--library-read-form miss-handler` (default) passes the backing rows as an
  `on_miss` functor that copies `backing + key * dim`, like the overlay;
  `backing` keeps the C8 pointer-argument signature. A dual arm needs a
  source review of the core (`dual-pool-accounting-<sha>.md`, registered in
  `driver/domain.py`). The nine overlay regressions do not apply in library
  mode; the pipeline oracle, sanitizers and every per-process gate still do.
- `--arm-order` sets the base order; `--order-policy rotate` rotates it by seed
  index and reverses it on odd indices (`alternate` is the original policy).
  The qualification records both; measurement must match them.
- `run.py diagnose` is a separately labeled instrumented pass
  (`libhkv2318_diag.so`, CUDA events between read, D2H and upsert). It needs
  the same qualification receipt and gates and never enters N.
- The dual allowance needs an exact source review per core revision
  (`driver/domain.py`, `DUAL_POOL_SOURCE_REVIEWS`); 9f0ffc8f is covered by
  `dual-pool-accounting-9f0ffc8f.md`.
