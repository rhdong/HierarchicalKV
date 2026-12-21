# Source and validation boundary

Core revision: `89ae69c1b0ea5de1e369113499f89f22c5f422fb`.
Fixed complete-service baseline: `c149d942c7c8b8df061997471db2a5fca0da14dd`.
Pre-cuCo lookup baseline: `1bc7657b9f25a23c0b460513e943e89f30f2481d`.

On H100 NVL with CUDA 13.0, the core's 22 native executables passed one complete
run: 263 GoogleTest cases, zero failed/disabled/skipped, plus four standalone
export variants. The 15 low-load lookup cases passed five independent seeded
processes with distinct recorded input signatures. The complete low-load
memcheck and synccheck runs passed once per tool.

The stress sanitizer execution used one existing case per process, retaining
every original case and aggregate body. The 61 GPU cases passed once per tool;
the pure CPU oracle passed separately with `--require-cuda-init no` and provides
no GPU instrumentation coverage.

Full-library sanitizer qualification remains incomplete. The large unchanged
`assign_score_test` allocation setup reported internal tracking-allocation
errors in the original memcheck run. A complete eight-case retry with
`--force-synchronization-limit 1024` reached its 7200-second limit without a
complete final result. The final unchanged eight-case retry at limit 8192 also
timed out after 7200 seconds (exit 124): seven cases completed, the last case
produced no round completion or final GoogleTest JSON. The original exit 86
summary contained 771 errors, 770 printed internal allocation errors and one
unexpanded unknown. The unknown is not classified as benign. Native and
synccheck runs of all eight cases passed; they do not replace memcheck.
All original failures remain in the verified evidence archive.

The combined revision has now passed the original service-domain qualification:
72 cells at seed42, including the preserved overlay/resource/pipeline/fused and
sanitizer chain. The uninstrumented service matrix contains 360 distinct service
processes, five input seeds per cell; the genuine 72 qualification samples are
reused once and 288 fresh processes complete the matrix. All 720 service/budget
commands returned zero, and the original numerical, order, mask, score,
resident-uniqueness, trace, actual-GPU and budget gates passed.

The separate lookup matrix passed 92 independent processes and its complete
post-timing audits: 72 regression processes (N=3 per configuration) and 20 target
processes (N=5 per arm). All HKV cells have complete resident-set/mask/bitwise
checks; the frozen cuco executable passes the original 25% point and all-hit
checks. Requested metadata flags alone are not accepted as dispatch proof.

These are independent domain results with `full_library_qualified=false`.
They do not turn the original allocation failure or either timeout into a pass.
The Uniform service goal is met, but retained Zipf/shift single-path losses
prevent an all-favorable AE1 conclusion. Results and immutable source/evidence
hashes are in [results-20261221](results-20261221/README.md). No merge-readiness,
release-safety or submitted-manuscript-adoption claim is made.
