"""Build isolated copies of the paired benchmarks. Never patch the checkout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REVISION = HERE.parents[1]
DRIVER = HERE.parent / "ae1_unified/driver"
LOCK_CORE = "c79175830d5110b0d76868dc465ee0415ba080e4"
DRIVER_REV = "14a7e4e547850d1e19153a3e465471ae4869ec69"
SERVICE_CORE = "89ae69c1b0ea5de1e369113499f89f22c5f422fb"
HASHES = json.loads((HERE / "overlay-hashes.json").read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply(tree, patch):
    # Zero-context diffs are valid only for the recorded preimage.
    def verify(index):
        for name, expected in HASHES[patch].items():
            f = tree / name
            if (digest(f) if f.exists() else None) != expected[index]:
                raise ValueError(
                    f"unexpected content for {name} at patch boundary {index}"
                )

    verify(0)
    subprocess.run(
        ["patch", "--batch", "--fuzz=0", "-p1", "-i", str(HERE / patch)],
        check=True,
        cwd=tree,
    )
    verify(1)


def extract(repo, tree, rev, *paths):
    # Only regular files from fixed commits, even in a shared object store.
    entries = subprocess.check_output(
        ["git", "-C", repo, "ls-tree", "-rz", rev, "--", *paths]
    )
    for line in entries.split(b"\0"):
        if not line:
            continue
        meta, name = line.decode().split("\t", 1)
        mode, kind, obj = meta.split()
        dest = tree / name
        if (
            kind != "blob"
            or mode not in ("100644", "100755")
            or not dest.resolve().is_relative_to(tree)
        ):
            raise ValueError(name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(
            subprocess.check_output(["git", "-C", repo, "cat-file", "blob", obj])
        )


def service(args, out, flags, run):
    controls = args.controls.resolve()
    sys.path.insert(0, str(DRIVER))
    from run import verify_build

    identity = verify_build(controls, REVISION, SERVICE_CORE)
    driver = out / "driver"
    shutil.copytree(
        DRIVER, driver, ignore=shutil.ignore_patterns("__pycache__", ".verification")
    )
    compare = driver / "compare_coalesced.py"
    shutil.copyfile(driver / "compare_hkv.py", compare)
    apply(driver, "ae1/coalesce.patch")
    header = controls / "overlay/include"
    for name, expected in identity["overlay_headers_sha256"].items():
        if digest(controls / "overlay" / name) != expected:
            raise ValueError(f"overlay mismatch: {name}")
    run(
        "coalesced",
        [
            *flags,
            "-lineinfo",
            "-Xcompiler=-fPIC",
            "--shared",
            "-I" + str(header),
            "-I" + str(driver),
            driver / "coalesced_constant.cu",
            "-o",
            out / "libhkv2318_coalesced.so",
        ],
    )
    run(
        "protection",
        [
            *flags,
            "-x",
            "cu",
            "-I" + str(driver / "tests"),
            driver / "tests/protection_test.cpp",
            "-ldl",
            "-o",
            out / "protection_test",
        ],
    )
    binaries = ["libhkv2318_coalesced.so", "protection_test"]
    return dict(
        core=SERVICE_CORE,
        controls=str(controls),
        revision=str(REVISION),
        controls_manifest=digest(controls / "build.json"),
        files={
            n: digest(out / n)
            for n in binaries + ["driver/" + p for p in HASHES["ae1/coalesce.patch"]]
        },
    )


def admission(args, out, flags, run):
    repo, gt = args.core_repo.resolve(), args.gtest_source.resolve()
    base = out / "legacy-src"
    extract(
        repo,
        base,
        LOCK_CORE,
        "include",
        "benchmark/benchmark_util.cuh",
        "tests/group_lock_test.cc.cu",
    )
    files = [
        "benchmark/revision2318/" + n
        for n in ("exp3e_review.cu", "concurrency_formal.cu")
    ]
    extract(repo, base, DRIVER_REV, *files)
    timing, api = [base / name for name in files]
    diag = base / "exp3e_diagnostic.cu"
    shutil.copyfile(timing, diag)
    apply(base, "ae2/diagnostic.patch")
    binaries = []
    objects = []
    inc = "-I" + str(gt / "include")
    for name in ("gtest-all", "gtest_main"):
        obj = out / (name + ".o")
        run(
            name,
            [
                args.cxx,
                "-std=c++17",
                "-O1",
                "-pthread",
                "-I" + str(gt),
                inc,
                "-c",
                gt / "src" / (name + ".cc"),
                "-o",
                obj,
            ],
        )
        objects.append(obj)

    def build(name, src, *sources):
        run(
            name,
            [
                *flags,
                "-I" + str(src / "include"),
                "-I" + str(base / "benchmark"),
                *sources,
                "-o",
                out / name,
            ],
        )
        binaries.append(name)

    build("rw", base, "-DUSE_RW_LOCK", timing)
    modes = ("legacy", "cohort") if args.packed else ("legacy", "fifo", "cohort")
    for mode in modes:
        tree = out / (mode + "-src")
        if tree != base:
            shutil.copytree(base, tree)
            apply(tree, "ae2/" + mode + ".patch")
        build(mode, tree, timing)
        if args.packed:
            if mode == "cohort":
                packed = out / "pack16-src"
                shutil.copytree(tree, packed)
                apply(packed, "ae2/packed.patch")
                build(
                    "pack16-test",
                    packed,
                    inc,
                    packed / "tests/group_lock_test.cc.cu",
                    packed / "tests/cohort_tests.cu",
                    *objects,
                )
                for arm in ("pack16", "pack16rw"):
                    define = ["-DUSE_RW_LOCK"] if arm == "pack16rw" else []
                    build(arm, packed, *define, timing)
                    build(arm + "-api", packed, *define, api)
                    build(
                        arm + "-edge", packed, *define, packed / "tests/packed_edges.cu"
                    )
            continue
        if mode != "legacy":
            tests = [tree / "tests/group_lock_test.cc.cu"]
            if mode == "cohort":
                tests.append(tree / "tests/cohort_tests.cu")
                build("cohort-api", tree, api)
            build(mode + "-test", tree, inc, *tests, *objects)
        diag_tree = out / ("diag-" + mode + "-src")
        shutil.copytree(tree / "include", diag_tree / "include")
        apply(diag_tree, "ae2/diag-" + mode + ".patch")
        build("diag-" + mode, diag_tree, diag)
    return dict(
        core=LOCK_CORE,
        driver=DRIVER_REV,
        driver_sha256=digest(timing),
        files={name: digest(out / name) for name in binaries},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    sub = parser.add_subparsers(required=True)
    cache = sub.add_parser("service")
    cache.add_argument("--controls", type=Path, required=True)
    cache.set_defaults(build=service)
    mixed = sub.add_parser("admission")
    mixed.add_argument("--gtest-source", required=True, type=Path)
    mixed.add_argument("--core-repo", type=Path, required=True)
    mixed.add_argument(
        "--packed", action="store_true", help="build the packed-probe matrix"
    )
    mixed.set_defaults(build=admission)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(REVISION):
        parser.error("choose a new build directory outside the benchmark tree")
    out.mkdir(parents=True, exist_ok=False)
    (out / "tmp").mkdir()
    flags = [args.nvcc, "-std=c++17", "-O3", "-arch=sm_90", "-Xcompiler=-pthread"]
    commands = []

    def run(name, argv):
        commands.append(list(map(str, argv)))
        print(name, flush=True)
        with (out / (name + ".log")).open("w") as log:
            subprocess.run(
                argv,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "TMPDIR": str(out / "tmp")},
            )

    record = args.build(args, out, flags, run)
    record["commands"] = commands
    (out / "paired.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
