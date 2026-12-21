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
