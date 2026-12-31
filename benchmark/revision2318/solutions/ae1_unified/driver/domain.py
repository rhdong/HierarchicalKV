"""Explicit evaluation eligibility, distinct from the old Uniform qualification.

No kernel/configuration is selected by distribution. Only the unchanged trace
generator sees the workload name. Native policies remain backend-specific.
"""
import json
import hashlib
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
# One exact source review per core revision; the dual allowance is refused for
# any core without one. Review files live next to this driver (ae1_unified/).
DUAL_POOL_SOURCE_REVIEWS = {
    "89ae69c1b0ea5de1e369113499f89f22c5f422fb": {
        "core_revision": "89ae69c1b0ea5de1e369113499f89f22c5f422fb",
        "reference": "unified-validation/dual-pool-accounting-final.md",
        "sha256": "687372dc61466c5d48beefdf770b1e831000c7ba7c3c705e26f0cd7f1101bc86",
        "observer": "epoch_metadata_host -> table.size -> get_workspace -> alloc_async",
    },
    "9f0ffc8f8d0e08cde5bc9cd5f58a5989ead645ec": {
        "core_revision": "9f0ffc8f8d0e08cde5bc9cd5f58a5989ead645ec",
        "reference": "ae1_unified/dual-pool-accounting-9f0ffc8f.md",
        "sha256": "ec50e98753a39e5f2111029a49026e25ffe3fcff96bac9171286d73fe8ab43a1",
        "observer": "epoch_metadata_host -> table.size -> get_workspace -> alloc_async",
    },
    "389c38414b8563b728fcc04d0fc55fd91faf15ed": {
        "core_revision": "389c38414b8563b728fcc04d0fc55fd91faf15ed",
        "reference": "ae1_unified/dual-pool-accounting-389c3841.md",
        "sha256": "a55eb5db90d77a270c6da49e385bd36a7a24416ee2febaf8ff449c59018a342d",
        "observer": "epoch_metadata_host -> table.size -> get_workspace -> alloc_async",
    },
}
DUAL_POOL_STAGES = ("setup", "after_first_service_before_audit", "after_first_audit")


def validate_dual_pool_snapshot(stage, state):
    if stage not in DUAL_POOL_STAGES or set(state) != {"reserved", "used", "high"}:
        raise ValueError("missing or unknown raw dual pool snapshot")
    if any(type(v) is not int or v < 0 for v in state.values()):
        raise ValueError("pool attributes must be exact nonnegative bytes")
    if not state["used"] <= state["reserved"] <= state["high"]:
        raise ValueError("inconsistent raw default-pool attributes")
    if stage != "after_first_audit" and any(state.values()):
        raise ValueError(f"dual default pool is not fresh/zero at {stage}: {state}")
    if stage == "after_first_audit" and not 0 < state["high"] <= 32 * 2**20:
        raise ValueError(f"first observer pool growth must be positive and <=32MiB: {state}")


def validate_dual_pool_proof(proof, core_revision):
    if not isinstance(proof, dict) or proof.get("schema") != 1:
        raise ValueError("actual three-phase dual pool proof required")
    review = DUAL_POOL_SOURCE_REVIEWS.get(core_revision)
    if review is None or review["core_revision"] != core_revision:
        raise ValueError("dual pool source review must be refreshed for this core revision")
    if proof.get("core_revision") != core_revision or proof.get("source_review") != review:
        raise ValueError("dual pool proof/source review identity mismatch")
    if proof.get("torch_allocator_backend") != "native" or proof.get("logical_cuda_device") != 0:
        raise ValueError("dual attribution requires actual native Torch allocator on logical device0")
    if proof.get("arm") not in ("dual", "dual-pinned") or proof.get("first_service_step") != 0:
        raise ValueError("dual proof must cover the first original-size service, including prefill")
    if proof.get("capture_order") != list(DUAL_POOL_STAGES) or set(proof.get("snapshots", {})) != set(DUAL_POOL_STAGES):
        raise ValueError("all three ordered raw snapshots are required")
    for stage in DUAL_POOL_STAGES:
        validate_dual_pool_snapshot(stage, proof["snapshots"][stage])
    growth = proof["snapshots"]["after_first_audit"]["high"] - proof["snapshots"]["after_first_service_before_audit"]["high"]
    if proof.get("first_observer_growth_bytes") != growth:
        raise ValueError("observer growth must be derived from the recorded raw phases")


def check_scope(args, huge=False):
    phase = os.environ.get("AE1_EVALUATION_PHASE")
    # "diagnostic" is the separately labeled instrumented single-arm pass; it
    # needs the same fresh qualification receipt as measurement and never
    # contributes a measured sample.
    if phase not in ("qualification", "measurement", "diagnostic"):
        raise ValueError("use run.py qualify, then run.py measure; this domain is unqualified by default")
    build_path = Path(os.environ["AE1_BUILD_JSON"])
    build = json.loads(build_path.read_text())
    if not build.get("complete"):
        raise ValueError("complete candidate build identity required")
    protocol = json.loads((HERE / "native-budget-protocol.json").read_text())
    if args.workload not in protocol["workload"] or args.seed not in protocol["seeds"]:
        raise ValueError("input outside the predeclared AE1 domain")
    if (args.vocab, args.batch, args.steps) != (
        protocol["vocabulary_per_table"], protocol["batch_per_table"], protocol["measured_steps"]
    ):
        raise ValueError("retain the original vocabulary, batch and measured steps")
    backend = "hugectr" if huge else "tbe" if args.arm == "tbe" else "dual" if args.dual else "hkv"
    eligible = [b for b in protocol["budgets"]
                if b["cache_rows_per_table"][backend] == args.cache_rows
                and b["common_prefill_steps"] == args.prefill_steps]
    if len(eligible) != 1:
        raise ValueError("cache rows/prefill must match one frozen backend budget")
    if phase in ("measurement", "diagnostic"):
        receipt = json.loads(Path(os.environ["AE1_QUALIFICATION_JSON"]).read_text())
        cell = [eligible[0]["working_budget_MiB"], args.workload, os.environ["HKV_TAG"]]
        if (not receipt.get("pass_all") or cell not in receipt["covered_cells"]
                or receipt["build_json_sha256"] != hashlib.sha256(build_path.read_bytes()).hexdigest()):
            raise ValueError("this exact candidate/backend/input domain needs fresh qualification")
    diagnostic = os.environ.get("AE1_DIAG_PHASES") is not None
    if diagnostic != (phase == "diagnostic"):
        raise ValueError("instrumented phase timing runs only in the separately labeled diagnostic phase")
    if phase == "diagnostic" and (huge or args.arm != "hkv" or args.dual or args.return_mode != "constant"
                                  or os.environ["HKV_TAG"] != "single"):
        raise ValueError("the diagnostic pass instruments only the complete single service")
    if huge:
        if args.return_mode == "overlap" and args.output_memory != "pinned":
            raise ValueError("native overlap requires pinned full output")
        return
    if args.tables != 26 or not args.standalone or not args.array_audit:
        raise ValueError("standalone 26-table service with complete resident audit required")
    if args.common_condition or args.dependent_compute:
        raise ValueError("retain the original standalone read-through timing protocol")
    if args.version not in (build["baseline_revision"], build["core_revision"]):
        raise ValueError("driver version must name an immutable built revision")
    if args.arm == "tbe":
        # Same native query/policy in both arms; output ownership is explicit.
        matched = os.environ["HKV_TAG"] == "tbe-pinned"
        if args.dual or args.dedup or args.return_mode != "serial":
            raise ValueError("TBE uses original requests and its native serial service")
        if args.reuse_output != matched or args.output_memory != ("pinned" if matched else "pageable"):
            raise ValueError("TBE primary allocates original output; only tbe-pinned reuses pinned output")
    elif args.dual:
        # MEMORY_MODE only accepts unique upsert keys and refreshes after find.
        if build["core_revision"] not in DUAL_POOL_SOURCE_REVIEWS:
            raise ValueError("dual pool allowance needs a source review for this explicit final core")
        matched = os.environ["HKV_TAG"] == "dual-pinned"
        if not args.dedup or args.return_mode != "serial":
            raise ValueError("dual requires timed unique+inverse and serial native service")
        if args.reuse_output != matched or args.output_memory != ("pinned" if matched else "pageable"):
            raise ValueError("dual primary allocates original output; only dual-pinned reuses pinned output")
    else:
        if args.dedup or not args.reuse_output:
            raise ValueError("single controls retain every raw request and reused full output")
        if args.return_mode not in ("serial", "constant"):
            raise ValueError("use serial component controls or the complete C8 service")
