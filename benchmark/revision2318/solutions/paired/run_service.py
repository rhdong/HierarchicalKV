"""Qualify and measure a fixed single-bucket adapter, C8, and HugeCTR."""

import json
import math
import os
from pathlib import Path
import statistics
import sys

from prepare import SERVICE_CORE
from run_common import Run, sha


def check_native(text, seed, gpu, pid=None, protection=False):
    """Require the full check record, not just a successful child exit."""
    records = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    if protection:
        (row,) = records
        assert row["pass"] and row["seed"] == seed and row["gpu_uuid"] == gpu
        assert row["protected_hits"] == 64 and row["low_score_rejected_requests"] == 577
        assert row["admitted"] == row["evicted"] > 0
        assert all(
            row[k]
            for k in ("scores", "resident_unique", "masks", "full_bitwise_returns")
        )
        return None
    hkv, huge, done = records
    assert hkv["engine"] == "hkv" and huge["engine"] == "hugectr"
    assert hkv["score_oracle"] and hkv["signature"] == huge["signature"]
    for row in (hkv, huge):
        assert (
            row["seed"] == seed
            and row["concurrent_shapes"] == 6
            and row["mixed_miss_batches"] == 4
        )
        assert row["full_bitwise_returns"] and row["masks"] and row["resident_unique"]
    assert (
        done["pass"]
        and done["gpu_uuid"] == gpu
        and done["seed"] == seed
        and done["cc"] == 90
    )
    if pid is not None:
        assert done["pid"] == pid
    return hkv["signature"]


def check_traces(rows):
    for workload in ("uniform", "zipf", "shift"):
        signatures = set()
        for seed in range(42, 47):
            a, b = [
                rows[budget, workload, seed, "single"]["main_trace_sha256"]
                for budget in (384, 512)
            ]
            assert a == b
            signatures.add(a)
        assert len(signatures) == 5


def candidate_check(row, budget, workload, seed, pid, candidate_identity):
    assert (
        row["process_id"] == pid and row["workload"] == workload and row["seed"] == seed
    )
    assert row["candidate_core_revision"] == candidate_identity["core_revision"]
    assert row["bridge_sha256"] == candidate_identity["new_native_sha256"]
    assert row["bridge_sha256"] in row["loaded_objects"].values()
    assert row["source_sha256"] == candidate_identity["new_host_sha256"]
    assert (
        row["protocol_revision"]
        == "batch_epoch_v2_with_timed_transparent_native_coalescing"
    )
    assert row["service_method_revision"] == candidate_identity["new_service_method"]
    assert row["steps"] == 64 and row["requests"] == 64 * 26 * 8192
    assert row["prefill_steps"] == budget["common_prefill_steps"]
    assert row["cache_rows_per_table"] == budget["cache_rows_per_table"]["hkv"]
    assert (
        row["tables"] == 26
        and row["vocabulary_per_table"] == 262144
        and row["requests_per_table"] == 8192
    )
    assert (
        row["cpu_output_buffer_bytes"] == 26 * 8192 * 32 * 4
        and row["host_output_is_pinned"]
        and row["reuse_output"]
    )
    assert row["return_mode"] == "constant" and row["output_memory"] == "pinned"
    assert row["standalone"] and not row["dual"] and not row["native_tbe_query"]
    assert row["gpu_batch_dedup"] and not row["host_batch_dedup"]
    assert row["score_policy"] == "batch_epoch_pre_admission_hit_refresh"
    assert row["torch"] == "2.7.0+cu126" and row["fbgemm"] == "1.2.0+cu126"
    assert (
        row["torch_allocator_backend"] == "native" and row["logical_cuda_device"] == 0
    )
    assert (
        row["python_debug"]
        and row["bitwise_full_return_pass"]
        and row["bitwise_negative_control_pass"]
        and row["score_oracle_pass"]
    )
    assert not row["ordinary_hkv_find_called"] and not row["candidate_option_requests"]
    for side in ["gpu_output_layout", "cpu_output_layout"]:
        assert (
            row[side]["shape"] == [26 * 8192, 32]
            and row[side]["stride"] == [32, 1]
            and row[side]["dtype"] == "torch.float32"
        )
    stats = row["stats"]
    assert len(stats) == 64 + budget["common_prefill_steps"]
    for i, s in enumerate(stats):
        assert (
            s["step"] == i
            and s["prefill"] == (i < budget["common_prefill_steps"])
            and s["requests"] == 26 * 8192
            and s["correct"]
        )
        assert math.isfinite(s["service_s"]) and s["service_s"] > 0
    assert math.isclose(
        row["service_s"],
        sum(s["service_s"] for s in stats if not s["prefill"]),
        rel_tol=1e-12,
    )
    native = row["native_coalescing"]
    assert native["raw_requests_including_prefill"] == len(stats) * 26 * 8192
    assert (
        0
        < native["unique_submissions_including_prefill"]
        <= native["raw_requests_including_prefill"]
    )
    assert native["workspace_bytes_in_CountAllocator"] > 0
    assert (
        row["standalone_memory"]["allocator_current"][0]
        >= native["workspace_bytes_in_CountAllocator"]
    )
    return row["gpu_uuid"].removeprefix("GPU-")


def main():
    job = Run(SERVICE_CORE)
    driver = job.root / "driver"
    out = job.out
    controls = Path(job.meta["controls"])
    revision = Path(job.meta["revision"])
    library = str(job.root / "libhkv2318_coalesced.so")
    if sha(controls / "build.json") != job.meta["controls_manifest"]:
        raise ValueError("the control build changed")
    sys.path.insert(0, str(driver))
    import run as original

    identity = original.verify_build(controls, revision, SERVICE_CORE)
    protocol = original.load(driver / "native-budget-protocol.json")
    candidate_identity = dict(
        identity,
        new_service_method="fixed_native_CUB_coalescing_C8_adapter_v1",
        new_native_sha256=sha(Path(library)),
        new_host_sha256=sha(driver / "compare_coalesced.py"),
        full_library_qualified=False,
    )
    candidate_build = out / "candidate-build.json"
    original.write(candidate_build, candidate_identity)
    job.env.update(
        AE1_REVISION_ROOT=str(revision),
        AE1_EVALUATION_PHASE="qualification",
        AE1_BUILD_JSON=str(controls / "build.json"),
    )
    python = sys.executable
    execute = job.call
    failures = []
    rows = {}
    process_ids = set()
    uuids = set()

    gpu_id = os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-")
    signatures = set()
    try:
        pipeline_env = dict(
            HKV_PIPELINE_LIBRARY=library,
            HUGECTR_PIPELINE_LIBRARY=str(controls / "libhugectr2318_overlap.so"),
            HKV_CONSTANT_MODE="1",
        )
        for tool in ("memcheck", "synccheck"):
            job.check_tool(tool, [controls / "pipeline_test", "42"], pipeline_env)
            check_native(job.text("pipeline-" + tool), 42, gpu_id)
        for seed in protocol["seeds"]:
            execute(
                f"protection-{seed}",
                [job.root / "protection_test", str(seed)],
                pipeline_env,
                timeout=60,
            )
            check_native(job.text(f"protection-{seed}"), seed, gpu_id, protection=True)
            label = f"coalesced-pipeline-{seed}"
            child = execute(
                label,
                [controls / "pipeline_test", str(seed)],
                pipeline_env,
                timeout=180,
            )
            signatures.add(check_native(job.text(label), seed, gpu_id, child))
        assert len(signatures) == 5
        # Existing overlay kernels are byte-identical. Run their relevant regression
        # once; earlier all-library evidence and its timeouts remain unchanged.
        execute(
            "unchanged-fused-regression",
            [str(controls / "fused_regression")],
            {"HKV_TEST_SEED": "42"},
            timeout=300,
        )
        fused = job.text("unchanged-fused-regression")
        assert (
            fused.splitlines().count("[  PASSED  ] 9 tests.") == 1
            and "[  SKIPPED ]" not in fused
        )
    except Exception as e:
        original.write(
            out / "qualification-failure.json",
            dict(reason=str(e), full_library_qualified=False),
        )
        raise

    covered = []
    for seed in protocol["seeds"]:
        for budget in protocol["budgets"]:
            d = budget["working_budget_MiB"]
            for workload in protocol["workload"]:
                if seed != 42 and [d, workload, "single-coalesced"] not in covered:
                    continue
                arms = ["single", "single-coalesced", "huge-overlap"]
                # Same fixed method throughout; alternate execution order by seed.
                if seed % 2:
                    arms.reverse()
                for arm in arms:
                    name = f"{arm}-{workload}-b{d}-{seed}"
                    try:
                        source_arm = "single" if arm == "single-coalesced" else arm
                        cmd, env, backend = original.command_for(
                            source_arm,
                            workload,
                            seed,
                            budget,
                            identity,
                            controls,
                            python,
                        )
                        if arm == "single-coalesced":
                            cmd[1] = str(driver / "compare_coalesced.py")
                            env.update(
                                HKV_LIBRARY=library,
                                HKV_TAG=arm,
                                AE1_BUILD_JSON=str(candidate_build),
                            )
                        if seed != 42:
                            env.update(
                                AE1_EVALUATION_PHASE="measurement",
                                AE1_QUALIFICATION_JSON=str(out / "qualification.json"),
                            )
                            if arm != "single-coalesced":
                                # Original control qualification binds its unchanged
                                # build JSON, separately from the new method receipt.
                                env["AE1_QUALIFICATION_JSON"] = str(
                                    out / "control-qualification.json"
                                )
                        pid = execute(name, cmd, env)
                        row = original.load(out / (name + ".stdout"))
                        gpu = (
                            candidate_check(
                                row, budget, workload, seed, pid, candidate_identity
                            )
                            if arm == "single-coalesced"
                            else original.check_record(
                                row, arm, workload, seed, identity, budget, pid
                            )
                        )
                        assert pid not in process_ids
                        process_ids.add(pid)
                        uuids.add(gpu)
                        execute(
                            name + "-budget",
                            [
                                python,
                                str(driver / "check_budget.py"),
                                str(out / (name + ".stdout")),
                                str(d),
                                backend,
                            ],
                        )
                        rows[d, workload, seed, arm] = row
                    except Exception as e:
                        failures.append(dict(name=name, error=str(e)))
                        original.write(out / "failures.json", failures)
                cell = [
                    rows.get((d, workload, seed, a))
                    for a in ["single", "single-coalesced", "huge-overlap"]
                ]
                if all(cell):
                    assert (
                        len({r["trace_sha256"] for r in cell})
                        == len({r["main_trace_sha256"] for r in cell})
                        == 1
                    )
                    if seed == 42:
                        covered.append([d, workload, "single-coalesced"])
        if seed == 42:
            q = dict(
                pass_all=len(covered) == 6,
                method="fixed_native_CUB_coalescing_C8_adapter_v1",
                covered_cells=covered,
                build_json_sha256=original.sha(candidate_build),
                input_seeds=[42],
                full_library_qualified=False,
                scope="new adapter qualification; seed42 reused once as independent sample1",
            )
            # A failing cell does not qualify any further measurements here. Raw
            # controls and all other qualified seed42 evidence remain available.
            original.write(out / "qualification.json", q)
            control_q = {
                **q,
                "covered_cells": [
                    [d, w, a] for d, w, _ in covered for a in ["single", "huge-overlap"]
                ],
                "build_json_sha256": original.sha(controls / "build.json"),
            }
            original.write(out / "control-qualification.json", control_q)
            if len(covered) != 6:
                break

    summary = []
    pairs = []
    for budget in protocol["budgets"]:
        d = budget["working_budget_MiB"]
        for workload in protocol["workload"]:
            valid = [
                s
                for s in protocol["seeds"]
                if all(
                    (d, workload, s, a) in rows
                    for a in ["single", "single-coalesced", "huge-overlap"]
                )
            ]
            for s in valid:
                c, b, h = [
                    rows[d, workload, s, a]
                    for a in ["single-coalesced", "single", "huge-overlap"]
                ]
                pairs.append(
                    dict(
                        budget_MiB=d,
                        workload=workload,
                        seed=s,
                        candidate_s=c["service_s"],
                        C8_s=b["service_s"],
                        HugeCTR_s=h["service_s"],
                        candidate_throughput_vs_C8=b["service_s"] / c["service_s"],
                        candidate_throughput_vs_HugeCTR=h["service_s"] / c["service_s"],
                        raw_requests=c["native_coalescing"][
                            "raw_requests_including_prefill"
                        ],
                        unique_submissions=c["native_coalescing"][
                            "unique_submissions_including_prefill"
                        ],
                    )
                )
            ps = [
                x for x in pairs if x["budget_MiB"] == d and x["workload"] == workload
            ]
            summary.append(
                dict(
                    budget_MiB=d,
                    workload=workload,
                    independent_N=len(valid),
                    mean_candidate_s=statistics.mean(x["candidate_s"] for x in ps)
                    if ps
                    else None,
                    mean_C8_s=statistics.mean(x["C8_s"] for x in ps) if ps else None,
                    mean_HugeCTR_s=statistics.mean(x["HugeCTR_s"] for x in ps)
                    if ps
                    else None,
                    throughput_gm_vs_C8=statistics.geometric_mean(
                        x["candidate_throughput_vs_C8"] for x in ps
                    )
                    if ps
                    else None,
                    throughput_gm_vs_HugeCTR=statistics.geometric_mean(
                        x["candidate_throughput_vs_HugeCTR"] for x in ps
                    )
                    if ps
                    else None,
                    loses_vs_C8=sum(x["candidate_throughput_vs_C8"] < 1 for x in ps),
                    loses_vs_HugeCTR=sum(
                        x["candidate_throughput_vs_HugeCTR"] < 1 for x in ps
                    ),
                )
            )
    job.verify()
    original.verify_build(controls, revision, SERVICE_CORE)
    if (
        failures
        or len(process_ids) != 90
        or len(rows) != 90
        or uuids != {os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-")}
    ):
        raise RuntimeError(
            "incomplete matrix or mismatched GPU. See commands and failures"
        )
    check_traces(rows)
    # Historical per-batch payload bytes count raw misses. Keep those records
    # intact and expose the actual logical gather count separately.
    work = []
    for (budget_mb, workload, seed, arm), row in sorted(rows.items()):
        if arm != "single-coalesced":
            continue
        measured = [s for s in row["stats"] if not s["prefill"]]
        unique_misses = sum(s["unique_pre_call_misses"] for s in measured)
        assert len(measured) == 64 and 0 <= unique_misses <= row["misses"]
        work.append(
            dict(
                budget_MiB=budget_mb,
                workload=workload,
                seed=seed,
                raw_misses=row["misses"],
                logical_gather_rows=unique_misses,
                logical_gather_bytes=unique_misses * 128,
            )
        )
    original.write(out / "logical-work.json", work)
    original.write(out / "pairs.json", pairs)
    original.write(out / "summary.json", summary)
    original.write(
        out / "status.json",
        dict(
            complete=not failures and all(x["independent_N"] == 5 for x in summary),
            failures=failures,
            gpu_uuid=list(uuids),
            full_library_qualified=False,
            protocol="separate_new_method; frozen controls unchanged",
        ),
    )


if __name__ == "__main__":
    main()
