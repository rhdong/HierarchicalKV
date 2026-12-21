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
complete final result. Its original native and synccheck runs passed; these do
not replace the missing memcheck result. All original failures are retained.

The generalized AE1 service evaluator and post-timing lookup oracle have
independent source reviews and CPU-only structural/compilation checks. The
complete new service-domain qualification, 360-sample service matrix and
92-process audited lookup matrix have not yet run. New performance N is zero.
This source delivery makes no new speedup, all-favorable-result, release-safety,
or manuscript-adoption claim. Fresh matching receipts are required before any
measurement result can be accepted.
