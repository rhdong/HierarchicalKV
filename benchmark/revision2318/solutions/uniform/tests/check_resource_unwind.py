#!/usr/bin/env python3
"""Compile/run exact adapter structs against CPU fake CUDA operations."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
ADAPTERS = [
    ("epoch_bridge.cu", "EpochCache", None),
    ("hugectr_serial.cu", "HugeService", "(void)cudaFree(missing_count);"),
    ("overlap.cu", "OverlapEpochCache", "(void)cudaStreamDestroy(copy_stream);"),
    ("hugectr_overlap.cu", "OverlapHugeService", "(void)cudaStreamDestroy(copy_stream);"),
]


def extract_struct(source, name):
    marker = "struct " + name + " "
    if source.count(marker) != 1:
        raise ValueError(f"expected exactly one actual adapter definition: {name}")
    start = source.index(marker)
    opening = source.index("{", start)
    # Skip comments/literals when counting braces. Keep the complete source
    # fragment byte-for-byte; no test-specific preprocessor branch is inserted.
    tokens = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[{}]')
    depth = 0
    for token in tokens.finditer(source, opening):
        if token.group() == "{":
            depth += 1
        elif token.group() == "}":
            depth -= 1
            if depth == 0:
                end = token.end()
                if source[end:end + 1] != ";":
                    raise ValueError("adapter struct terminator changed")
                return source[start:end + 1] + "\n"
    raise ValueError(f"unclosed adapter definition: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    snippets, identities = {}, {}
    for filename, name, cleanup in ADAPTERS:
        contents = (HERE.parent / filename).read_text()
        snippet = extract_struct(contents, name)
        if cleanup is not None and snippet.count(cleanup) != 1:
            raise ValueError(f"expected exactly one unwind cleanup in {filename}")
        snippets[name] = snippet
        identities[filename] = hashlib.sha256(contents.encode()).hexdigest()
    results = []
    variants = [("normal", None, None, None)] + [
        ("without_" + name + "_cleanup", name, cleanup, "leaked owned resources")
        for _, name, cleanup in ADAPTERS if cleanup is not None]
    variants += [
        ("without_reserve_rollback", "HugeService",
         "      (void)cudaFree(new_indices);", "leaked reserve resources"),
        ("without_audit_rollback", "EpochCache",
         "rollback(Pinned, new_keys);", "leaked audit resources"),
    ]
    for variant, omitted, mutation, diagnostic in variants:
        destination = out if omitted is None else out / variant
        destination.mkdir(exist_ok=True)
        fragments = []
        for _, name, _ in ADAPTERS:
            snippet = snippets[name]
            if name == omitted:
                if snippet.count(mutation) != 1:
                    raise ValueError(f"expected one rollback mutation target: {variant}")
                snippet = snippet.replace(mutation, "(void)0;", 1)
            fragments.append(snippet)
        (destination / "resource_adapters.inc").write_text("\n".join(fragments))
        executable = destination / "resource_unwind"
        command = [args.cxx, "-std=c++17", "-O1", "-pthread", "-I" + str(destination),
                   str(HERE / "resource_unwind_test.cpp"), "-o", str(executable)]
        with (destination / "compile.log").open("w") as log:
            compiled = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                      check=False).returncode
        if compiled:
            raise RuntimeError(f"resource fault test compile failed: {destination / 'compile.log'}")
        result = subprocess.run([str(executable)], capture_output=True, text=True,
                                timeout=30, check=False)
        (destination / "stdout").write_text(result.stdout)
        (destination / "stderr").write_text(result.stderr)
        if omitted is None:
            if result.returncode != 0 or '{"pass":true,"scenarios":50}' not in result.stdout:
                raise RuntimeError(f"actual adapter fault test failed: {destination / 'stderr'}")
        elif result.returncode == 0 or diagnostic not in result.stderr:
            raise RuntimeError(f"missing-cleanup negative control was not rejected: {omitted}")
        results.append(dict(variant=variant, exit=result.returncode,
                            expected_failure=omitted is not None, pass_check=True))
    report = dict(pass_all=True, source_sha256=identities, cpu_only=True,
                  actual_source_scenarios=50, constructor_scenarios=22,
                  reserve_scenarios=16, audit_scenarios=12,
                  rejected_missing_cleanup_mutations=5,
                  cases=results)
    (out / "resource-unwind.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Resource unwind/transaction PASS: 50 CPU scenarios, 5 rejected cleanup mutations; {out}")


if __name__ == "__main__":
    main()
