#!/usr/bin/env python3
"""Full AE1 replay using the existing drivers: qualify first, measure second.

This is an experiment entry point, not a qualification receipt. No GPU work is
performed unless an explicit action, candidate SHA, build and output are given.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
import uuid
from domain import validate_dual_pool_proof

HERE = Path(__file__).resolve().parent
PRIMARY = ("single", "dual", "tbe", "huge-overlap")
HUGE_CONTROLS = ("huge-serial", "huge-common-serial")
MATCHED_NATIVE = ("dual-pinned", "tbe-pinned")
COMPONENTS = ("single-baseline", "single-core", "single-core-pinned")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def verify_build(build, revision_root, candidate):
    identity = load(build / "build.json")
    if not identity.get("complete") or identity["core_revision"] != candidate:
        raise ValueError("fresh complete build must match explicit combined core SHA")
    if len(candidate) != 40 or any(c not in "0123456789abcdef" for c in candidate):
        raise ValueError("complete immutable combined core SHA required")
    for name, expected in identity["artifacts_sha256"].items():
        if sha(build / name) != expected:
            raise ValueError("binary changed: " + name)
    for name, expected in identity.get("generated_configuration_sha256", {}).items():
        if sha(build / name) != expected:
            raise ValueError("candidate configuration source changed: " + name)
    for name, expected in identity["source_sha256"].items():
        if sha(HERE / name) != expected:
            raise ValueError("private evaluation source changed: " + name)
    for name, expected in identity["shared_source_sha256"].items():
        if sha(revision_root / name) != expected:
            raise ValueError("unchanged shared module differs: " + name)
    return identity


def command_for(arm, workload, seed, budget, identity, build, python):
    huge = arm.startswith("huge-")
    dual, tbe = arm in ("dual", "dual-pinned"), arm in ("tbe", "tbe-pinned")
    backend = "hugectr" if huge else "dual" if dual else "tbe" if tbe else "hkv"
    tag = ("baseline" if arm == "single-baseline" else "overlay" if arm == "single"
           else "core_optin" if arm == "single-core-optin" else "core")
    env = dict(HKV_LIBRARY=str(build / ("libhkv2318_" + tag + ".so")), HKV_TAG=arm)
    cmd = [python, str(HERE / ("compare_hugectr.py" if huge else "compare_hkv.py"))]
    if not huge:
        cmd += ["tbe" if tbe else "hkv"]
    cmd += [workload, str(seed), "--cache-rows", str(budget["cache_rows_per_table"][backend]),
            "--vocab", "262144", "--batch", "8192", "--steps", "64",
            "--prefill-steps", str(budget["common_prefill_steps"])]
    if huge:
        env["HUGECTR_LIBRARY"] = str(build / ("libhugectr2318_" +
            ("serial" if arm == "huge-serial" else "overlap") + ".so"))
        cmd += ["--output-memory", "pinned", "--return-mode",
                "overlap" if arm == "huge-overlap" else "serial"]
    else:
        cmd += ["--standalone", "--array-audit", "--version",
                identity["baseline_revision" if tag == "baseline" else "core_revision"],
                "--return-mode", "constant" if arm == "single" else "serial",
                "--output-memory", "pinned" if arm in ("single", "single-core-pinned", *MATCHED_NATIVE) else "pageable"]
        if dual:
            cmd += ["--dual", "--dedup"]
        if arm in MATCHED_NATIVE or (not dual and not tbe):
            cmd += ["--reuse-output"]
    return cmd, env, backend


def check_record(row, arm, workload, seed, identity, budget, pid):
    if row["process_id"] != pid or row["seed"] != seed or row["workload"] != workload:
        raise ValueError("actual process/input identity mismatch")
    if row["candidate_core_revision"] != identity["core_revision"]:
        raise ValueError("candidate identity mismatch")
    if row.get("torch_allocator_backend") != "native" or row.get("logical_cuda_device") != 0:
        raise ValueError("actual native Torch allocator on logical CUDA device0 is required")
    if set(row.get("torch_allocator_environment", {})) != {
            "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "PYTORCH_NO_CUDA_MEMORY_CACHING"}:
        raise ValueError("actual allocator environment must be recorded without modifying it")
    if not all(row[k] for k in ("python_debug", "bitwise_full_return_pass", "bitwise_negative_control_pass")):
        raise ValueError("bitwise full-return checks did not pass")
    if row["steps"] != 64 or row["requests"] != 64 * 26 * 8192 or row["cpu_output_buffer_bytes"] != 26 * 8192 * 32 * 4:
        raise ValueError("full workload/output was reduced")
    prefill = budget["common_prefill_steps"]
    stats = row["stats"]
    if row["prefill_steps"] != prefill or len(stats) != prefill + 64:
        raise ValueError("prefill or measured batch count changed")
    if any(s["step"] != i or s["prefill"] != (i < prefill) or s["requests"] != 26 * 8192
           or not math.isfinite(s["service_s"]) or s["service_s"] <= 0 for i, s in enumerate(stats)):
        raise ValueError("invalid batch accounting")
    total = sum(s["service_s"] for s in stats if not s["prefill"])
    if not math.isclose(total, row["service_s"], rel_tol=1e-12):
        raise ValueError("service total must sum 64 measured batches")
    huge = arm.startswith("huge-")
    dual, tbe = arm in ("dual", "dual-pinned"), arm in ("tbe", "tbe-pinned")
    backend = "hugectr" if huge else "dual" if dual else "tbe" if tbe else "hkv"
    if row["cache_rows"] != 26 * budget["cache_rows_per_table"][backend]:
        raise ValueError("native usable capacity differs from the frozen backend budget")
    module = ("libhugectr2318_" + ("serial" if arm == "huge-serial" else "overlap") + ".so"
              if huge else "libhkv2318_" + ("baseline" if arm == "single-baseline" else
                      "overlay" if arm == "single" else "core_optin" if arm == "single-core-optin" else "core") + ".so")
    if row["bridge_sha256"] != identity["artifacts_sha256"][module] or row["bridge_sha256"] not in row["loaded_objects"].values():
        raise ValueError("actual loaded native module does not match the built control")
    source = "compare_hugectr.py" if huge else "compare_hkv.py"
    if row["source_sha256"] != identity["source_sha256"][source]:
        raise ValueError("timed Python source identity mismatch")
    if huge:
        if not row["full_returns_and_native_masks_verified"]:
            raise ValueError("native HugeCTR mask/return oracle failed")
        if not row["host_output_is_pinned"] or not row["reuse_output"]:
            raise ValueError("strong HugeCTR controls must retain pinned reused complete output")
    else:
        if dual:
            proof = row.get("dual_pool_proof")
            validate_dual_pool_proof(proof, identity["core_revision"])
            if proof.get("process_id") != pid or proof.get("arm") != arm:
                raise ValueError("dual pool phases belong to another service process/control")
            memory = row["standalone_memory"]
            if proof["snapshots"]["setup"] != memory["pool_before"]:
                raise ValueError("dual setup proof differs from the original raw setup counter")
            if not proof["snapshots"]["after_first_audit"]["high"] <= memory["pool_after"]["high"] <= 32 * 2**20:
                raise ValueError("later pool high-water growth is not covered by the observer allowance")
        if not row["score_oracle_pass"] or any(not s["correct"] for s in stats):
            raise ValueError("numeric/resident score oracle failed")
        if row["dual"] != dual or row["gpu_batch_dedup"] != dual:
            raise ValueError("raw single/TBE or legal dual uniqueness semantics changed")
        if row["native_tbe_query"] != tbe:
            raise ValueError("TBE must actually serve native queries")
        if tbe and (not row["native_class"].startswith("fbgemm_gpu.")
                or not any("fbgemm" in name for name in row["loaded_objects"])):
            raise ValueError("native FBGEMM class/loaded implementation not evidenced")
        expected_options = identity.get("candidate_option_requests", {}) if arm == "single-core-optin" else {}
        if row["candidate_option_requests"] != expected_options:
            raise ValueError("candidate-only opt-in requests differ from the built control")
        if row["ordinary_hkv_find_called"] != (arm != "single" and not tbe):
            raise ValueError("ordinary find/C8 bypass applicability record is inconsistent")
        expected_reuse = arm in MATCHED_NATIVE or (not dual and not tbe)
        expected_pinned = arm in ("single", "single-core-pinned", *MATCHED_NATIVE)
        if row["reuse_output"] != expected_reuse or row["host_output_is_pinned"] != expected_pinned:
            raise ValueError("actual full-output reuse/pinning differs from the selected native control")
        for side in ("gpu_output_layout", "cpu_output_layout"):
            layout = row[side]
            if layout["shape"] != [26 * 8192, 32] or layout["stride"] != [32, 1] or layout["dtype"] != "torch.float32":
                raise ValueError("canonical full native output shape/stride/dtype not evidenced")
    return str(uuid.UUID(row["gpu_uuid"].removeprefix("GPU-")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "qualify", "measure"))
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--combined-core-sha", required=True)
    p.add_argument("--revision-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--qualification", type=Path, help="successful fresh qualify directory; required before measure")
    p.add_argument("--controls", choices=("none", "huge", "strong", "all"), default="strong")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--timeout", type=int, default=900)
    a = p.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE") or a.timeout <= 0:
        p.error("assertions must remain enabled; positive child timeout required")
    build, revision_root = a.build.resolve(), a.revision_root.resolve()
    identity = verify_build(build, revision_root, a.combined_core_sha)
    protocol = load(HERE / "native-budget-protocol.json")
    arms = PRIMARY + (HUGE_CONTROLS if a.controls in ("huge", "strong", "all") else ())
    if a.controls in ("strong", "all"):
        arms += MATCHED_NATIVE
    if a.controls == "all":
        arms += COMPONENTS
    if a.controls == "all" and identity.get("candidate_option_requests"):
        arms += ("single-core-optin",)
    cells = [(b, w, arm) for b in protocol["budgets"] for w in protocol["workload"] for arm in arms]
    scope = [[b["working_budget_MiB"], w, arm] for b, w, arm in cells]
    if a.action == "plan":
        print(json.dumps(dict(core=identity["core_revision"], primary_processes=120,
            selected_independent_measurement_samples=len(cells) * 5,
            new_service_processes_after_qualification=len(cells) * 4,
            arms=arms, qualified=False), indent=2))
        return
    qualification = None
    if a.action == "measure":
        if a.qualification is None:
            p.error("fresh candidate qualification is required before N=5")
        qdir = a.qualification.resolve()
        qualification = load(qdir / "qualification.json")
        if not qualification.get("pass_all") or qualification["build_json_sha256"] != sha(build / "build.json"):
            raise ValueError("qualification is absent or belongs to another candidate/build")
        if not all(cell in qualification["covered_cells"] for cell in scope):
            raise ValueError("qualification did not cover the selected input/backend domain")
        if qualification["input_seeds"] != [protocol["seeds"][0]]:
            raise ValueError("the retained first paired seed must be the frozen seed42")
        for name, expected in qualification["evidence_sha256"].items():
            if sha(qdir / name) != expected:
                raise ValueError("qualification evidence changed: " + name)
    out = a.out.resolve()
    if out == HERE or HERE in out.parents:
        p.error("keep runtime outputs outside the immutable private source directory")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "build.json", identity)
    write(out / "protocol.json", protocol)
    base_env = {k: v for k, v in os.environ.items() if k not in
                ("GTEST_TOTAL_SHARDS", "GTEST_SHARD_INDEX", "GTEST_SHARD_STATUS_FILE")}
    base_env.update(PYTHONDONTWRITEBYTECODE="1", AE1_REVISION_ROOT=str(revision_root),
        AE1_EVALUATION_PHASE="qualification" if a.action == "qualify" else "measurement",
        AE1_BUILD_JSON=str(build / "build.json"))
    if qualification:
        base_env["AE1_QUALIFICATION_JSON"] = str(qdir / "qualification.json")
    write(out / "environment.json", {k: base_env.get(k) for k in
        ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "OMP_NUM_THREADS", "AE1_EVALUATION_PHASE",
         "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "PYTORCH_NO_CUDA_MEMORY_CACHING")})
    records = []

    def run(name, command, extra=None):
        record = dict(name=name, argv=command, started_unix=time.time())
        with (out / (name + ".stdout")).open("w") as stdout, (out / (name + ".stderr")).open("w") as stderr:
            try:
                process = subprocess.Popen(command, env={**base_env, **(extra or {})},
                    stdout=stdout, stderr=stderr, start_new_session=True)
                record["process_id"] = process.pid
                try:
                    status = process.wait(timeout=a.timeout)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    status = 124
            except OSError as error:
                stderr.write(str(error) + "\n")
                status = 127
                record["spawn_error"] = str(error)
        record.update(exit=status, finished_unix=time.time())
        records.append(record)
        write(out / "commands.json", records)
        if status:
            raise RuntimeError(f"{name} failed ({status}); retained logs at {out}")
        return record["process_id"]

    if a.action == "qualify":
        # Preserve every existing pipeline/fused/resource test and sanitizer gate.
        run("overlay-validation", [a.python, str(HERE / "validate_overlay.py"), "--build", str(build),
            "--out", str(out / "overlay-validation"), "--mode", "validate", "--sanitizers",
            "--python", a.python, "--timeout", str(a.timeout)])
        if not load(out / "overlay-validation/validation.json")["pass_all"]:
            raise ValueError("original overlay qualification did not pass")
    rows, uuids, pids = {}, set(), set()
    seeds = [protocol["seeds"][0]] if a.action == "qualify" else protocol["seeds"]
    replay_seeds = seeds if a.action == "qualify" else seeds[1:]
    if qualification:
        # The first full, uninstrumented replay already ran exactly these
        # sources/configurations on this GPU. Preserve its real PID/timings and
        # provenance as sample one; do not execute seed42 twice to make N=5.
        previous = {record["name"]: record for record in load(qdir / "commands.json")}
        seed = seeds[0]
        for budget, workload, arm in cells:
            d = budget["working_budget_MiB"]
            name = f"{arm}-{workload}-b{d}-{seed}"
            row = load(qdir / (name + ".stdout"))
            for label in (name, name + "-budget"):
                record = dict(previous[label], reused_from_qualification=str(qdir))
                if record["exit"]:
                    raise ValueError("a failed qualification sample cannot enter N=5")
                records.append(record)
                for extension in (".stdout", ".stderr"):
                    (out / (label + extension)).write_bytes((qdir / (label + extension)).read_bytes())
            pid = previous[name]["process_id"]
            uuids.add(check_record(row, arm, workload, seed, identity, budget, pid))
            if pid in pids:
                raise ValueError("qualification reused a process across service cells")
            pids.add(pid)
            rows[d, workload, seed, arm] = row
        write(out / "commands.json", records)
        write(out / "reused-qualification.json", dict(directory=str(qdir), seed=seed,
            service_samples=len(cells), qualification_json_sha256=sha(qdir / "qualification.json")))
    for seed in replay_seeds:
        for budget in protocol["budgets"]:
            d = budget["working_budget_MiB"]
            for workload in protocol["workload"]:
                order = arms if seed % 2 == 0 else tuple(reversed(arms))
                paired = []
                for arm in order:
                    name = f"{arm}-{workload}-b{d}-{seed}"
                    command, env, backend = command_for(arm, workload, seed, budget, identity, build, a.python)
                    pid = run(name, command, env)
                    row = load(out / (name + ".stdout"))
                    uuids.add(check_record(row, arm, workload, seed, identity, budget, pid))
                    if pid in pids:
                        raise ValueError("expected a distinct process for every paired service run")
                    pids.add(pid)
                    run(name + "-budget", [a.python, str(HERE / "check_budget.py"),
                        str(out / (name + ".stdout")), str(d), backend])
                    rows[d, workload, seed, arm] = row
                    paired.append(row)
                if any(len({r[k] for r in paired}) != 1 for k in ("trace_sha256", "main_trace_sha256")):
                    raise ValueError("paired complete/measured logical traces differ")
    if len(uuids) != 1:
        raise ValueError("paired services used different actual GPUs")
    for workload in protocol["workload"]:
        for seed in seeds:
            if len({rows[b["working_budget_MiB"], workload, seed, "single"]["main_trace_sha256"]
                    for b in protocol["budgets"]}) != 1:
                raise ValueError("original measured trace must match across capacities")
    gpu = next(iter(uuids))
    if qualification and qualification["gpu_uuid"] != gpu:
        raise ValueError("measure on the freshly qualified physical GPU or qualify again")
    verify_build(build, revision_root, a.combined_core_sha)
    write(out / "dual-pool-proofs.json", [
        dict(budget_MiB=d, workload=w, seed=s, arm=arm, proof=row["dual_pool_proof"])
        for (d, w, s, arm), row in rows.items() if arm in ("dual", "dual-pinned")])
    if a.action == "qualify":
        evidence = {str(f.relative_to(out)): sha(f) for f in out.rglob("*") if f.is_file()}
        write(out / "qualification.json", dict(pass_all=True, core_revision=identity["core_revision"],
            build_json_sha256=sha(build / "build.json"), covered_cells=scope, input_seeds=seeds,
            gpu_uuid=gpu, evidence_sha256=evidence, scope="fresh domain replay plus preserved overlay/sanitizer gates; no N=5 ranking"))
    else:
        summary = []
        for budget in protocol["budgets"]:
            d = budget["working_budget_MiB"]
            for workload in protocol["workload"]:
                if len({rows[d, workload, s, "single"]["main_trace_sha256"] for s in seeds}) != 5:
                    raise ValueError("five distinct actual measured input traces required")
                huge_arms = [arm for arm in arms if arm.startswith("huge-")]
                fastest = min(huge_arms, key=lambda arm: statistics.mean(rows[d, workload, s, arm]["service_s"] for s in seeds))
                for arm in arms:
                    times = [rows[d, workload, s, arm]["service_s"] for s in seeds]
                    ratio = math.exp(statistics.mean(math.log(rows[d, workload, s, fastest]["service_s"] / rows[d, workload, s, arm]["service_s"]) for s in seeds))
                    summary.append(dict(budget_MiB=d, workload=workload, arm=arm, independent_N=5,
                        classification="primary complete service" if arm in PRIMARY else "component/control",
                        selected_control_set=a.controls,
                        matched_native_output_controls=[name for name in MATCHED_NATIVE if name in arms],
                        gpu_uuid=gpu, mean_64_batch_total_service_s=statistics.mean(times),
                        mean_batch_ms=statistics.mean(times) * 1000 / 64,
                        fastest_fixed_hugectr_arm=fastest, paired_throughput_gm_vs_fastest_hugectr=ratio,
                        slower_than_fastest_hugectr=ratio < 1))
        write(out / "summary.json", summary)
    print(f"{a.action} completed; results retained at {out}; no universal or all-positive claim")


if __name__ == "__main__":
    main()
