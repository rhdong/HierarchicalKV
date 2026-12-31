#!/usr/bin/env python3
"""One-command AE1 cache-service run on one exclusive H100 NVL.

Local steps: CPU static check, build (driver/build.py, CUDA 13.0, sm_90) for an
explicit core commit, package, submit through an H100 runner, then analyze
the harvested evidence. The node runs node_run.sh: pinned venv, run.py
qualify, run.py measure (N seeds, fixed arm-order policy) and an optional
instrumented diagnostic pass of the single arm. All driver gates stay on.

Example (baseline, overlay C8 single arm, three HugeCTR controls):
  python3 pipeline.py --core 9f0ffc8f --single-mode overlay --controls huge \\
      --order-policy rotate --runner /path/h100-run.sh --work /new/dir \\
      --task ae1-base-r1 --minutes 110
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
DRIVER = HERE.parent / "driver"
REVISION = HERE.parents[2]  # benchmark/revision2318
SHARED = ["native_adapter/config.py", "native_adapter/embedding_config.py",
          "native_adapter/__init__.py", "resident_audit.py", "ae1_batch_epoch.py"]
BUILD_FILES = ("build.json", "pipeline_test", "fused_regression", "candidate-options.json")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def log_run(cmd, log, env=None, cwd=None):
    with open(log, "w") as f:
        f.write(json.dumps([str(c) for c in cmd]) + "\n")
        f.flush()
        rc = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT,
                            env=env, cwd=cwd).returncode
    if rc:
        raise SystemExit(f"step failed ({rc}): see {log}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--core", required=True, help="core commit (any rev that resolves to one commit)")
    p.add_argument("--single-mode", choices=("overlay", "library"), default="overlay")
    p.add_argument("--library-read-method", default="find_and_assign_scores_constant")
    p.add_argument("--library-read-form", choices=("miss-handler", "backing"), default="miss-handler")
    p.add_argument("--library-upsert-method", default="insert_or_assign")
    p.add_argument("--controls", choices=("none", "huge", "strong", "all"), default="huge")
    p.add_argument("--arm-order", default="", help="comma-separated base arm order (default: driver order)")
    p.add_argument("--order-policy", choices=("alternate", "rotate"), default="rotate")
    p.add_argument("--reverse-order", action="store_true",
                   help="run every per-seed arm order backwards (second, order-reversed run)")
    p.add_argument("--seeds", default="42,43,44,45,46")
    p.add_argument("--diag-workloads", default="zipf,uniform", help="empty string: no diagnostic pass")
    p.add_argument("--diag-seeds", default="42")
    p.add_argument("--work", type=Path, required=True, help="new local work directory")
    p.add_argument("--reuse-build", type=Path, help="existing complete build directory for the same core/mode")
    p.add_argument("--task", required=True, help="runner task name [A-Za-z0-9._-]")
    p.add_argument("--minutes", type=int, default=110)
    p.add_argument("--runner", default=os.environ.get("AE1_H100_RUNNER"),
                   help="h100-run.sh <pkg> <task> <receipt> <minutes> [node]")
    p.add_argument("--node", default="")
    p.add_argument("--package-only", action="store_true")
    p.add_argument("--core-repo", type=Path, default=None)
    p.add_argument("--hugectr-source", type=Path, required=True,
                   help="HugeCTR root with gpu_cache/{include,src} (hash-checked by build.py)")
    p.add_argument("--gtest-source", type=Path, required=True, help="GoogleTest googletest/ directory")
    p.add_argument("--nvcc", default="/usr/local/cuda-13.0/bin/nvcc")
    p.add_argument("--sanitizer", type=Path, default=Path("/usr/local/cuda-13.0/compute-sanitizer"))
    p.add_argument("--uv", type=Path, default=Path.home() / ".local/bin/uv")
    a = p.parse_args()
    if not a.package_only and not a.runner:
        p.error("--runner (or AE1_H100_RUNNER) is required unless --package-only")
    repo = (a.core_repo or Path(git(HERE, "rev-parse", "--show-toplevel"))).resolve()
    core = git(repo, "rev-parse", "--verify", a.core + "^{commit}")
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    driver_head = git(HERE, "rev-parse", "HEAD")
    dirty = git(HERE, "status", "--porcelain", "--", str(HERE.parent))
    record = dict(core=core, core_request=a.core, single_mode=a.single_mode,
                  library_methods=dict(read=a.library_read_method, upsert=a.library_upsert_method,
                                       read_form=a.library_read_form)
                  if a.single_mode == "library" else None,
                  controls=a.controls, arm_order=a.arm_order or None, order_policy=a.order_policy,
                  reverse_order=a.reverse_order,
                  seeds=a.seeds, diag_workloads=a.diag_workloads, diag_seeds=a.diag_seeds,
                  task=a.task, minutes=a.minutes, driver_commit=driver_head,
                  driver_tree_dirty=bool(dirty), argv=sys.argv)
    (work / "pipeline.json").write_text(json.dumps(record, indent=2) + "\n")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}

    # 1. CPU-only source gate (timed blocks, assertions, pool contracts).
    log_run([sys.executable, DRIVER / "static_check.py", "--upstream-uniform",
             REVISION / "solutions/uniform", "--revision-root", REVISION],
            work / "static-check.log", env)

    # 2. Build, or reuse a complete build of the same core and single mode.
    if a.reuse_build:
        build = a.reuse_build.resolve()
        identity = json.loads((build / "build.json").read_text())
        assert identity.get("complete") and identity["core_revision"] == core
        assert identity.get("single_mode", "overlay") == a.single_mode
        assert identity.get("library_methods") == record["library_methods"]
        assert bool(identity.get("diagnostic_module")) == bool(a.diag_workloads)
    else:
        build = work / "build"
        cmd = [sys.executable, DRIVER / "build.py", "--core-repo", repo, "--combined-core-sha", core,
               "--revision-root", REVISION, "--hugectr-source", a.hugectr_source,
               "--gtest-source", a.gtest_source, "--nvcc", a.nvcc, "--out", build,
               "--single-mode", a.single_mode]
        if a.single_mode == "library":
            cmd += ["--library-read-method", a.library_read_method,
                    "--library-read-form", a.library_read_form,
                    "--library-upsert-method", a.library_upsert_method]
        if a.diag_workloads:
            cmd += ["--diagnostic"]
        log_run(cmd, work / "build.log", env)
        identity = json.loads((build / "build.json").read_text())
    for name, expected in identity["artifacts_sha256"].items():
        assert sha(build / name) == expected, name
    for name, expected in identity["source_sha256"].items():
        assert sha(DRIVER / name) == expected, ("driver changed after build", name)

    # 3. Package: driver, built artifacts, shared modules, sanitizer, uv.
    pkg = work / "pkg"
    pkg.mkdir()
    shutil.copytree(DRIVER, pkg / "driver", ignore=shutil.ignore_patterns("__pycache__"))
    (pkg / "build").mkdir()
    for name in list(identity["artifacts_sha256"]) + [n for n in BUILD_FILES if (build / n).is_file()]:
        (pkg / "build" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(build / name, pkg / "build" / name)
    for name in identity.get("generated_configuration_sha256", {}):
        (pkg / "build" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(build / name, pkg / "build" / name)
    shutil.copytree(build / "logs", pkg / "build/logs")
    for name in SHARED:
        (pkg / "revision" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REVISION / name, pkg / "revision" / name)
    shutil.copytree(a.sanitizer, pkg / "sanitizer", symlinks=False)
    shutil.copy2(a.uv, pkg / "uv")
    shutil.copy2(HERE / "mirrors.txt", pkg / "mirrors.txt")
    shutil.copy2(HERE / "node_run.sh", pkg / "run.sh")
    (pkg / "config.json").write_text(json.dumps(dict(
        core=core, controls=a.controls, arm_order=a.arm_order or None,
        order_policy=a.order_policy, reverse_order=a.reverse_order, seeds=a.seeds,
        diag_workloads=a.diag_workloads or None, diag_seeds=a.diag_seeds,
        single_mode=a.single_mode, driver_commit=driver_head), indent=2) + "\n")
    files = sorted(f for f in pkg.rglob("*") if f.is_file())
    (pkg / "MANIFEST.sha256").write_text("".join(
        f"{sha(f)}  {f.relative_to(pkg)}\n" for f in files))
    archive = work / "package.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=6) as tar:
        for f in sorted(pkg.rglob("*")):
            tar.add(f, arcname=str(f.relative_to(pkg)), recursive=False)
    record.update(package=str(archive), package_sha256=sha(archive),
                  package_bytes=archive.stat().st_size, build=str(build),
                  build_json_sha256=sha(build / "build.json"))
    (work / "pipeline.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"package {archive} sha256 {record['package_sha256']} ({record['package_bytes']} bytes)")
    if a.package_only:
        return

    # 4. Submit; the runner owns allocation, leases, streaming and cleanup.
    receipt = work / "receipt"
    cmd = ["bash", a.runner, archive, a.task, receipt, str(a.minutes)] + ([a.node] if a.node else [])
    with open(work / "runner.log", "w") as f:
        rc = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT).returncode
    record.update(runner_exit=rc, receipt=str(receipt))
    if (receipt / "job.id").is_file():
        record["slurm_job"] = (receipt / "job.id").read_text().strip()
    (work / "pipeline.json").write_text(json.dumps(record, indent=2) + "\n")

    # 5. Analyze whatever evidence came back (failures are reported, not hidden).
    evidence = receipt / "raw/evidence"
    if evidence.is_dir():
        log_run([sys.executable, HERE / "analyze.py", evidence, "--out", work / "analysis"],
                work / "analyze.log", env)
    print(f"runner exit {rc}; receipt {receipt}; analysis {work / 'analysis.md'}")
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
