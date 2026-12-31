#!/usr/bin/env python3
"""Validate and measure the opt-in Uniform service; every child has its own log."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="new result directory")
    p.add_argument("--mode", choices=["validate"], default="validate")
    p.add_argument("--python", default=sys.executable, help="pinned Torch/FBGEMM environment")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--sanitizers", action="store_true", help="also run memcheck and synccheck")
    a = p.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        p.error("assertions must remain enabled in driver and children")
    build = a.build.resolve()
    identity = json.loads((build / "build.json").read_text())
    if not identity.get("complete"):
        p.error("build is incomplete")
    for name, expected in identity["artifacts_sha256"].items():
        if sha(build / name) != expected:
            raise ValueError(f"build artifact changed: {name}")
    # The shared imports and service scripts are part of the measured identity.
    for name, expected in identity["source_sha256"].items():
        if sha(HERE / name) != expected:
            raise ValueError(f"benchmark source changed since build: {name}")
    for name, expected in identity["shared_source_sha256"].items():
        if sha(Path(os.environ["AE1_REVISION_ROOT"]) / name) != expected:
            raise ValueError(f"shared carrier/audit source changed: {name}")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((HERE / "manifest.json").read_text())
    (out / "build.json").write_text(json.dumps(identity, indent=2) + "\n")
    environment = {k: os.environ.get(k) for k in
                   ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "OMP_NUM_THREADS")}
    (out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    base_env = {k: v for k, v in os.environ.items()
                if k not in ("GTEST_TOTAL_SHARDS", "GTEST_SHARD_INDEX", "GTEST_SHARD_STATUS_FILE")}
    base_env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Each actual GPU child confirms the H100 NVL class in the retained oracle.
    # Preserve the visible-device inventory for independent hardware checks.
    smi = shutil.which("nvidia-smi")
    if smi:
        with (out / "gpu-inventory.txt").open("w") as log:
            subprocess.run([smi, "-q"], stdout=log, stderr=subprocess.STDOUT, check=True)
    records = []

    def run(name, command, env=None):
        record = dict(name=name, argv=command, started_unix=time.time())
        with (out / (name + ".stdout")).open("w") as stdout, \
             (out / (name + ".stderr")).open("w") as stderr:
            try:
                status = subprocess.run(command, env={**base_env, **(env or {})},
                    stdout=stdout, stderr=stderr, timeout=a.timeout, check=False).returncode
            except subprocess.TimeoutExpired:
                status = 124
        record.update(exit=status, finished_unix=time.time())
        records.append(record)
        (out / "commands.json").write_text(json.dumps(records, indent=2) + "\n")
        if status:
            raise RuntimeError(f"{name} failed ({status}); see {out / (name + '.stderr')}")

    # The single service module under test: the C8 overlay, or in library mode
    # the bridge to the unmodified core. The nine fused regressions call the
    # injected overlay methods and exist only in overlay mode.
    single_module = "libhkv2318_" + identity.get("single_tag", "overlay") + ".so"
    fused = identity.get("single_mode", "overlay") == "overlay"
    libraries = dict(HKV_PIPELINE_LIBRARY=str(build / single_module),
        HUGECTR_PIPELINE_LIBRARY=str(build / "libhugectr2318_overlap.so"),
        HKV_CONSTANT_MODE="1")
    if a.mode in ("validate", "all"):
        run("resource_unwind", [str(build / "resource_unwind/resource_unwind")])
        gtest_flags = ["--gtest_filter=*", "--gtest_repeat=1", "--gtest_color=no",
                       "--gtest_also_run_disabled_tests=0"]
        for seed in manifest["workload"]["seeds"]:
            run(f"pipeline-{seed}", [str(build / "pipeline_test"), str(seed)], libraries)
            if not fused:
                continue
            run(f"fused-{seed}", [str(build / "fused_regression")] + gtest_flags,
                {"HKV_TEST_SEED": str(seed)})
            fused_output = (out / f"fused-{seed}.stdout").read_text()
            if "[  PASSED  ] 9 tests." not in fused_output:
                raise ValueError("expected all nine preserved regression tests to pass")
        # Signatures prove that the five process seeds alter actual test input.
        signatures = {"hkv": set(), "hugectr": set()}
        for seed in manifest["workload"]["seeds"]:
            lines = [json.loads(line) for line in
                     (out / f"pipeline-{seed}.stdout").read_text().splitlines()
                     if line.startswith("{")]
            for entry in lines:
                if "engine" in entry:
                    signatures[entry["engine"]].add(entry["signature"])
            if not lines[-1].get("pass"):
                raise ValueError("pipeline did not emit final pass marker")
        if any(len(values) != 5 for values in signatures.values()):
            raise ValueError("five distinct actual-input signatures required")
        if a.sanitizers:
            sanitizer = shutil.which("compute-sanitizer")
            if not sanitizer:
                raise RuntimeError("--sanitizers requested but compute-sanitizer unavailable")
            for tool in ["memcheck", "synccheck"]:
                run(tool + "-pipeline", [sanitizer, "--tool", tool,
                    "--error-exitcode", "99", str(build / "pipeline_test"), "42"], libraries)
                if fused:
                    run(tool + "-fused", [sanitizer, "--tool", tool,
                        "--error-exitcode", "99", str(build / "fused_regression")] + gtest_flags,
                        {"HKV_TEST_SEED": "42"})
        (out / "validation.json").write_text(json.dumps(dict(
            independent_input_seeds=manifest["workload"]["seeds"],
            independent_N=5, pass_all=True, sanitizers=a.sanitizers,
            constructor_unwind_cpu_scenarios=22,
            reserve_cpu_scenarios=16, audit_cpu_scenarios=12,
            upstream_full_suite_included=False,
            single_module=single_module,
            fused_regressions="nine run" if fused else "not applicable: library mode has no injected overlay",
            scope="retained nine fused regressions and actual-library pipeline oracle"),
            indent=2) + "\n")

    if a.mode in ("measure", "all"):
        # Core/pageable isolates generic library changes. Core/pinned separates
        # the host-output policy from fusion and the complete service pipeline.
        arms = ["baseline", "core", "core-pinned", "c8", "huge-serial",
                "huge-common-serial", "huge-overlap"]
        measurements = {}
        for seed in manifest["workload"]["seeds"]:
            order = arms if seed % 2 == 0 else list(reversed(arms))
            for budget, config in manifest["workload"]["budgets"].items():
                for arm in order:
                    name = f"{arm}-b{budget}-{seed}"
                    huge = arm.startswith("huge")
                    library = "baseline" if arm == "baseline" else (
                        "overlay" if arm == "c8" else "core")
                    env = dict(HKV_LIBRARY=str(build / ("libhkv2318_" + library + ".so")),
                               HKV_TAG=arm)
                    command = [a.python, str(HERE / ("compare_hugectr.py" if huge else "compare_hkv.py"))]
                    if not huge:
                        command += ["hkv"]
                    command += ["uniform", str(seed), "--cache-rows",
                        str(config["huge_rows" if huge else "hkv_rows"]),
                        "--vocab", "262144", "--batch", "8192", "--steps", "64",
                        "--prefill-steps", str(config["prefill"])]
                    if huge:
                        env["HUGECTR_LIBRARY"] = str(build / ("libhugectr2318_" +
                            ("serial" if arm == "huge-serial" else "overlap") + ".so"))
                        command += ["--output-memory", "pinned", "--return-mode",
                                    "overlap" if arm == "huge-overlap" else "serial"]
                    else:
                        command += ["--standalone", "--array-audit", "--reuse-output",
                            "--version", identity["baseline_revision" if arm == "baseline" else "core_revision"],
                            "--output-memory", "pinned" if arm in ("c8", "core-pinned") else "pageable",
                            "--return-mode", "constant" if arm == "c8" else "serial"]
                    run(name, command, env)
                    run(name + "-budget", [a.python, str(HERE / "check_budget.py"),
                        str(out / (name + ".stdout")), budget, "hugectr" if huge else "hkv"])
                    measurements[(budget, seed, arm)] = json.loads((out / (name + ".stdout")).read_text())
        summary = []
        canonical_uuids = {str(uuid.UUID(row["gpu_uuid"].removeprefix("GPU-")))
                           for row in measurements.values()}
        if len(canonical_uuids) != 1:
            raise ValueError("timed processes used different GPUs")
        for budget in manifest["workload"]["budgets"]:
            for seed in manifest["workload"]["seeds"]:
                rows = [measurements[(budget, seed, arm)] for arm in arms]
                if len({row["trace_sha256"] for row in rows}) != 1:
                    raise ValueError("paired full traces differ")
                if len({row["main_trace_sha256"] for row in rows}) != 1:
                    raise ValueError("paired measured traces differ")
                if any(not row["bitwise_full_return_pass"] for row in rows):
                    raise ValueError("full return oracle failed")
            for arm in arms:
                times = [measurements[(budget, seed, arm)]["service_s"]
                         for seed in manifest["workload"]["seeds"]]
                ratios = [measurements[(budget, seed, "baseline")]["service_s"] /
                          measurements[(budget, seed, arm)]["service_s"]
                          for seed in manifest["workload"]["seeds"]]
                summary.append(dict(budget_MiB=int(budget), arm=arm, independent_N=5,
                    gpu_uuid=next(iter(canonical_uuids)),
                    mean_64_batch_total_service_s=statistics.mean(times),
                    mean_batch_ms=statistics.mean(times) / 64 * 1000,
                    paired_throughput_geomean_vs_baseline=math.exp(statistics.mean(map(math.log, ratios))),
                    classification="generic core only" if arm == "core" else "complete service control"))
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # Detect accidental binary replacement during a long run.
    for name, expected in identity["artifacts_sha256"].items():
        if sha(build / name) != expected:
            raise ValueError(f"build artifact changed during run: {name}")
    print(f"{a.mode} passed; artifacts: {out}")


if __name__ == "__main__":
    main()
