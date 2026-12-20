#!/usr/bin/env python3
"""Build standalone Uniform controls from immutable core and vendor sources."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

from inject_overlay import inject

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_files(root, expected):
    for name, sha in expected.items():
        if digest(root / name) != sha:
            raise ValueError(f"source hash mismatch: {root / name}")


def commit(repo, revision):
    result = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--verify", revision + "^{commit}"],
        text=True,
    ).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", result):
        raise ValueError("expected one SHA-1 core commit")
    return result


def extract(repo, revision, out):
    archive = subprocess.check_output(
        ["git", "-C", str(repo), "archive", revision, "include"]
    )
    out.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
        for member in stream.getmembers():
            relative = Path(member.name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("unsafe core archive path")
            if not (member.isfile() or member.isdir()):
                raise ValueError("core archive must contain regular files/directories")
        stream.extractall(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--core-repo", type=Path, required=True)
    p.add_argument("--core-revision", help="defaults to reviewed manifest pin")
    p.add_argument("--hugectr-source", type=Path, required=True,
                   help="HugeCTR root containing frozen gpu_cache/{include,src}")
    p.add_argument("--gtest-source", type=Path,
                   help="GoogleTest directory containing src/gtest-all.cc")
    p.add_argument("--out", type=Path, required=True, help="new build directory")
    p.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    p.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    p.add_argument("--arch", default="sm_90")
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    manifest = json.loads((HERE / "manifest.json").read_text())
    selected = a.core_revision or manifest["reviewed_core_revision"]
    if not selected:
        p.error("supply --core-revision until a reviewed core pin is recorded")
    repo, huge = a.core_repo.resolve(), a.hugectr_source.resolve()
    reviewed = commit(repo, selected)
    baseline = commit(repo, manifest["baseline_revision"])
    check_files(HERE.parents[1], manifest["shared_source_sha256"])
    check_files(huge, manifest["huge_source_sha256"])
    if not a.prepare_only and a.gtest_source is None:
        p.error("--gtest-source is required to build the preserved regression tests")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "logs").mkdir()
    # All writable compiler scratch is owned by this build output.
    (out / "tmp").mkdir()
    env = {**os.environ, "TMPDIR": str(out / "tmp")}
    extract(repo, baseline, out / "baseline")
    extract(repo, reviewed, out / "core")
    shutil.copytree(out / "core", out / "overlay")
    before = {str(f.relative_to(out / "core")): digest(f)
              for f in (out / "core/include").rglob("*") if f.is_file()}
    changed = inject(out / "overlay")
    # A private vendor snapshot makes later source-tree edits immaterial.
    for name in manifest["huge_source_sha256"]:
        dst = out / "vendor" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(huge / name, dst)
    check_files(out / "vendor", manifest["huge_source_sha256"])
    after = {str(f.relative_to(out / "overlay")): digest(f)
             for f in (out / "overlay/include").rglob("*") if f.is_file()}
    if sorted(k for k in before if before[k] != after[k]) != sorted(changed):
        raise ValueError("overlay changed unexpected core files")
    identity = dict(schema=1, baseline_revision=baseline, core_revision=reviewed,
                    reviewed_default_pin=manifest["reviewed_core_revision"],
                    core_headers_sha256=before, overlay_headers_sha256=after,
                    vendor_sha256=manifest["huge_source_sha256"],
                    shared_source_sha256=manifest["shared_source_sha256"],
                    source_sha256={str(f.relative_to(HERE)): digest(f)
                                   for f in HERE.rglob("*") if f.is_file()
                                   and "__pycache__" not in f.parts
                                   and ".verification" not in f.parts}, commands=[])
    identity_path = out / "build.json"
    identity_path.write_text(json.dumps(identity, indent=2) + "\n")
    if a.prepare_only:
        print(f"Prepared immutable controls and isolated overlay: {out}")
        return

    def run(name, command):
        identity["commands"].append(dict(name=name, argv=command))
        identity_path.write_text(json.dumps(identity, indent=2) + "\n")
        with (out / "logs" / (name + ".log")).open("w") as log:
            status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                    env=env, check=False).returncode
        if status:
            raise RuntimeError(f"{name} failed ({status}); see {out / 'logs' / (name + '.log')}")

    run("resource_unwind", [sys.executable, str(HERE / "tests/check_resource_unwind.py"),
        "--cxx", a.cxx, "--out", str(out / "resource_unwind")])
    nvcc = shutil.which(a.nvcc)
    if not nvcc:
        raise RuntimeError("nvcc unavailable; supply --nvcc")
    flags = [nvcc, "-std=c++17", "-O3", "-lineinfo", "-arch=" + a.arch,
             "-Xcompiler=-pthread"]
    for tag, source in [("baseline", "epoch_bridge.cu"),
                        ("core", "epoch_bridge.cu"),
                        ("overlay", "overlap_constant.cu")]:
        run(tag, flags + ["-I" + str(out / tag / "include"),
                         "-Xcompiler=-fPIC", "--shared", str(HERE / source),
                         "-o", str(out / ("libhkv2318_" + tag + ".so"))])
    vendor_flags = ["-DLIBCUDACXX_VERSION",
                    "-I" + str(out / "vendor/gpu_cache/include"),
                    "-I" + str(out / "vendor/gpu_cache/src")]
    for tag in ["serial", "overlap"]:
        run("hugectr_" + tag, flags + vendor_flags + ["-Xcompiler=-fPIC", "--shared",
            str(HERE / ("hugectr_" + tag + ".cu")), "-o",
            str(out / ("libhugectr2318_" + tag + ".so"))])
    run("pipeline_test", flags + ["-x", "cu", str(HERE / "tests/pipeline_test.cpp"),
                                 "-ldl", "-o", str(out / "pipeline_test")])
    gtest = a.gtest_source.resolve()
    for name in ["gtest-all", "gtest_main"]:
        run(name, [a.cxx, "-std=c++17", "-O2", "-pthread", "-I" + str(gtest),
                   "-I" + str(gtest / "include"), "-c", str(gtest / "src" / (name + ".cc")),
                   "-o", str(out / (name + ".o"))])
    identity["gtest_source_sha256"] = {
        str(f.relative_to(gtest)): digest(f) for f in gtest.rglob("*")
        if f.is_file() and f.suffix in (".h", ".cc")}
    run("fused_regression", flags + ["-I" + str(out / "overlay/include"),
        "-I" + str(gtest / "include"), str(HERE / "tests/full-boundary-regression.cu"),
        str(out / "gtest-all.o"), str(out / "gtest_main.o"), "-o", str(out / "fused_regression")])
    identity["artifacts_sha256"] = {f.name: digest(f) for f in out.iterdir()
        if f.is_file() and (f.suffix == ".so" or f.name in ("pipeline_test", "fused_regression"))}
    identity["artifacts_sha256"]["resource_unwind/resource_unwind"] = digest(
        out / "resource_unwind/resource_unwind")
    identity["complete"] = True
    identity_path.write_text(json.dumps(identity, indent=2) + "\n")
    print(f"Built controls, overlay and preserved tests: {out}")


if __name__ == "__main__":
    main()
