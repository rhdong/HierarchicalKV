# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Validate all-hit Figure 6 results for the original and sparse lookup builds."""

import argparse
import math
from pathlib import Path

BATCH = 1 << 20
CAPACITY = 128 << 20
OFFERED = CAPACITY // 4


def _query_hash(directory, seed, arm):
    stem = directory / f"sparse-{seed}-{arm}"
    if stem.with_suffix(".exit").read_text().strip() != "0":
        raise ValueError(f"{stem}: unsuccessful exit")
    rows = stem.with_suffix(".stdout").read_text().splitlines()
    state = f"STATE,4,25,{seed},{CAPACITY},{OFFERED},{OFFERED - BATCH},{OFFERED}"
    if len(rows) != 7 or rows[:2] != [state, f"LAST,{BATCH}"]:
        raise ValueError(f"{stem}: unexpected state, last batch or repeat count")
    hashes = set()
    for repeat, row in enumerate(rows[2:], start=3):
        tag, index, query, hits, lookup, gather = row.split(",")
        if (tag, index, hits) != ("FIND", str(repeat), str(BATCH)):
            raise ValueError(f"{stem}: expected FIND {repeat} with {BATCH} hits")
        if not (math.isfinite(float(lookup)) and float(lookup) > 0 and float(gather) == 0):
            raise ValueError(f"{stem}: invalid time for inline lookup")
        hashes.add(int(query))
    if len(hashes) != 1 or not 0 <= min(hashes) < 2**64:
        raise ValueError(f"{stem}: inconsistent or invalid query hash")
    return hashes.pop()


def main():
    """Read five pairs of .stdout and .exit files and fail on any mismatch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    directory = parser.parse_args().results
    seen = set()
    for seed in range(12345, 12350):
        control = _query_hash(directory, seed, "fig4")
        candidate = _query_hash(directory, seed, "lookup")
        if control != candidate or control in seen:
            raise ValueError(f"seed {seed}: unpaired or repeated query hash")
        seen.add(control)
    print("PASS: 5 distinct paired queries, full occupancy accounting and all hits")


if __name__ == "__main__":
    main()
