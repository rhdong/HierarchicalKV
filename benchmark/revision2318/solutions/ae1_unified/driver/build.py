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
import signal
import subprocess
import time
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
    p.add_argument("--combined-core-sha", required=True, help="explicit final combined PR263 commit; no qualified default")
    p.add_argument("--revision-root", required=True, type=Path, help="unchanged paper benchmark/revision2318 directory")
    p.add_argument("--candidate-options-json", type=Path,
                   help="optional reviewed final boolean option fields; compiled only in a separate candidate opt-in control")
    p.add_argument("--hugectr-source", type=Path, required=True,
                   help="HugeCTR root containing frozen gpu_cache/{include,src}")
    p.add_argument("--gtest-source", type=Path,
                   help="GoogleTest directory containing src/gtest-all.cc")
    p.add_argument("--out", type=Path, required=True, help="new build directory")
    p.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    p.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    p.add_argument("--arch", default="sm_90")
    p.add_argument("--timeout", type=int, default=1800, help="per-build-child timeout seconds")
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    if a.timeout <= 0:
        p.error("positive build timeout required")
    manifest = json.loads((HERE / "manifest.json").read_text())
    origins = json.loads((HERE / "upstream-sources.json").read_text())
    if digest(HERE / "native-budget-protocol.json") != origins["budget_protocol_sha256"]:
        p.error("the frozen original AE1 budget protocol changed")
    selected = a.combined_core_sha
    if not re.fullmatch(r"[0-9a-f]{40}", selected):
        p.error("--combined-core-sha must be a complete immutable commit SHA")
    if not selected:
        p.error("supply the explicit final --combined-core-sha")
    repo, huge = a.core_repo.resolve(), a.hugectr_source.resolve()
    reviewed = commit(repo, selected)
    baseline = commit(repo, manifest["baseline_revision"])
    revision_root = a.revision_root.resolve()
    check_files(revision_root, manifest["shared_source_sha256"])
    check_files(huge, manifest["huge_source_sha256"])
    if not a.prepare_only and a.gtest_source is None:
        p.error("--gtest-source is required to build the preserved regression tests")
    out = a.out.resolve()
    if out == HERE or HERE in out.parents:
        p.error("build outside this immutable private source directory")
    out.mkdir(parents=True, exist_ok=False)
    (out / "logs").mkdir()
    # All writable compiler scratch is owned by this build output.
    (out / "tmp").mkdir()
    env = {**os.environ, "TMPDIR": str(out / "tmp"), "AE1_REVISION_ROOT": str(revision_root)}
    extract(repo, baseline, out / "baseline")
    extract(repo, reviewed, out / "core")
    option_requests, option_declarations = {}, {}
    if a.candidate_options_json:
        request = json.loads(a.candidate_options_json.read_text())
        if request.get("core_revision") != reviewed or not request.get("source_contract"):
            p.error("option request must identify this final SHA and its reviewed applicability contract")
        option_requests = request["fields"]
        if not option_requests or any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)
                or type(value) is not bool for name, value in option_requests.items()):
            p.error("only explicitly reviewed boolean field requests are supported")
        header = (out / "core/include/merlin_hashtable.cuh").read_text()
        options_begin = header.index("struct HashTableOptions")
        options_end = header.index("};", options_begin)
        for name in option_requests:
            declaration = re.search(r"\bbool\s+" + re.escape(name) +
                r"\s*(?:=\s*(?:true|false)|\{\s*(?:true|false)\s*\})\s*;",
                header[options_begin:options_end])
            if not declaration:
                p.error("requested final boolean option is absent/incompatible: " + name)
            option_declarations[name] = declaration.group(0)
        config = out / "candidate-options"
        config.mkdir()
        (config / "candidate_options.inc").write_text("".join(
            "o." + name + " = " + str(value).lower() + ";\n" for name, value in sorted(option_requests.items())))
        (config / "candidate_options_manifest.h").write_text(
            "#define AE1_CANDIDATE_OPTIONS_JSON " + json.dumps(json.dumps(option_requests, sort_keys=True)) + "\n")
        (out / "candidate-options.json").write_text(json.dumps(request, indent=2) + "\n")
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
                    candidate_option_requests=option_requests, option_declarations=option_declarations,
                    candidate_option_contract=(request if a.candidate_options_json else None),
                    generated_configuration_sha256={str(f.relative_to(out)): digest(f)
                        for f in out.rglob("candidate_option*") if f.is_file()},
                    reviewed_default_pin=None, revision_root=str(revision_root),
                    evaluation_scope="fresh qualification required for full AE1 input domain",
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
        record = dict(name=name, argv=command, started_unix=time.time(), timeout_s=a.timeout)
        identity["commands"].append(record)
        identity_path.write_text(json.dumps(identity, indent=2) + "\n")
        with (out / "logs" / (name + ".log")).open("w") as log:
            try:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                         env=env, start_new_session=True)
                record["process_id"] = child.pid
                try:
                    status = child.wait(timeout=a.timeout)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
                    status = 124
            except OSError as error:
                log.write(str(error) + "\n")
                record["spawn_error"] = str(error)
                status = 127
        record.update(exit=status, finished_unix=time.time())
        identity_path.write_text(json.dumps(identity, indent=2) + "\n")
        if status:
            raise RuntimeError(f"{name} failed ({status}); see {out / 'logs' / (name + '.log')}")

    run("resource_unwind", [sys.executable, str(HERE / "tests/check_resource_unwind.py"),
        "--cxx", a.cxx, "--out", str(out / "resource_unwind")])
    nvcc = shutil.which(a.nvcc)
    if not nvcc:
        raise RuntimeError("nvcc unavailable; supply --nvcc")
    flags = [nvcc, "-std=c++17", "-O3", "-lineinfo", "-arch=" + a.arch,
             "-Xcompiler=-pthread"]
    modules = [("baseline", "epoch_bridge.cu"),
                        ("core", "epoch_bridge.cu"),
                        ("overlay", "overlap_constant.cu")]
    if option_requests:
        modules.append(("core_optin", "epoch_bridge.cu"))
    for tag, source in modules:
        options = (["-DAE1_CANDIDATE_OPTIONS", "-I" + str(out / "candidate-options")]
                   if tag == "core_optin" else [])
        tree = "core" if tag == "core_optin" else tag
        run(tag, flags + options + ["-I" + str(out / tree / "include"),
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
