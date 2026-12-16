"""Create a labeled experimental overlay; never modify the pinned core tree.

These are mechanism ablations, not alternate product releases. A random choice
keeps the scans and global admission check, so it is not an optimized random
cache baseline. No production ranking may pool an overlay with the core.
"""

import argparse
import hashlib
import io
import json
import pathlib
import subprocess
import tarfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=["baseline", "random_full_pair", "gate_off", "force_low", "force_high"])
    parser.add_argument("output", type=pathlib.Path)
    args = parser.parse_args()
    core = "c79175830d5110b0d76868dc465ee0415ba080e4"
    args.output.mkdir(parents=True, exist_ok=False)
    archive = subprocess.check_output(["git", "archive", core, "include", "benchmark/benchmark_util.cuh"])
    with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
        stream.extractall(args.output, filter="data")
    edits = []

    def replace(relative, old, new, expected):
        path = args.output / relative
        before = path.read_text()
        assert before.count(old) == expected, (relative, before.count(old), expected)
        after = before.replace(old, new)
        path.write_text(after)
        edits.append(dict(path=relative, substitutions=expected,
                          old=old, new=new,
                          before_sha256=hashlib.sha256(before.encode()).hexdigest(),
                          after_sha256=hashlib.sha256(after.encode()).hexdigest()))

    upsert = "include/merlin/core_kernels/upsert.cuh"
    if args.variant == "random_full_pair":
        replace("include/merlin/core_kernels/dual_bucket_upsert.cuh",
                "(!b2_has_candidates || min_b1_global <= min_b2_global)",
                "(!b2_has_candidates || ((Murmur3HashDevice(key_cur + score_cur * K(0x9e3779b97f4a7c15ULL) + K(0xd1b54a32d192ed03ULL)) & 1) == 0))", 1)
    elif args.variant == "gate_off":
        for predicate, count in [("score < min_score", 2), ("score_cur < min_score_global", 2), ("score <= min_score", 1)]:
            replace(upsert, "if (" + predicate + ")", "if (false && (" + predicate + "))", count)
    elif args.variant in ("force_low", "force_high"):
        value = "0.0f" if args.variant == "force_low" else "1.0f"
        # This changes the selector input only. Bucket contents and the scored
        # operation stay unchanged. Low selects the legal width-specific TLP.
        replace(upsert, "static void select_kernel(Params& params, cudaStream_t& stream) {",
                "static void select_kernel(Params& params, cudaStream_t& stream) {\n    params.load_factor = " + value + ";  // REVIEW ABLATION ONLY", 1)
    inventory = {str(p.relative_to(args.output)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(args.output.rglob("*")) if p.is_file()}
    (args.output / "review-variant.json").write_text(json.dumps(
        dict(core=core, variant=args.variant, experimental_overlay=bool(edits),
             edits=edits, files=inventory), indent=2) + "\n")


if __name__ == "__main__":
    main()
