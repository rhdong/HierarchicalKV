"""Pair raw request rates from the two non-unique upsert arms."""

import argparse
import csv
import math
from statistics import geometric_mean, median
from pathlib import Path
import sys

from compare import CELLS, FIELDS, SHAPE


EXPECTED = {k for k in CELLS if k[0] == "insert_or_assign" and k[-1] == "nonunique"}


def load(folder, arm, seed):
    stem = folder / f"{arm}-{seed}"
    (source,) = [
        stem.with_suffix(s) for s in (".csv", ".stdout") if stem.with_suffix(s).exists()
    ]
    ec = stem.with_suffix(".exit")
    if ec.exists() and ec.read_text().strip() != "0":
        raise ValueError(f"failed {stem}")
    if stem.with_suffix(".stderr").read_text().splitlines()[-1:] != [
        f"PASS 24 cells {arm}"
    ]:
        raise ValueError(f"incomplete {stem}")
    result = {}
    with source.open() as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"bad header {stem}")
        for row in reader:
            key = (
                row["op"],
                int(row["dim"]),
                int(row["load_pct"]),
                row["distribution"],
                row["mode"],
            )
            times = [float(row[k]) for k in FIELDS[-3:]]
            if (
                None in row
                or key not in EXPECTED
                or key in result
                or int(row["seed"]) != seed
                or int(row["initial_keys"]) != (1 << 20) * key[2] // 100
                or int(row["requests"]) != 458752
                or int(row["misses"]) != 7168
                or not 7168 < int(row["distinct"]) < 458752
                or not all(math.isfinite(t) and t > 0 for t in times)
            ):
                raise ValueError(f"bad data {stem} {key}")
            result[key] = (
                (int(row["fingerprint"]), int(row["distinct"])),
                458752 / median(times) / 1000,
            )
    if result.keys() != EXPECTED:
        raise ValueError(f"missing cells {stem}")
    return result


def compare(folder, seeds):
    paired = {k: [] for k in EXPECTED}
    for seed in seeds:
        base, trial = (load(folder, arm, seed) for arm in ("fallback", "sorted"))
        for key in EXPECTED:
            (fp, a), (other, b) = base[key], trial[key]
            if fp != other:
                raise ValueError(f"unmatched input {key} {seed}")
            paired[key].append((a, b, b / a))
    for key, pairs in sorted(paired.items()):
        a, b, ratios = zip(*pairs)
        yield [
            *key,
            len(pairs),
            geometric_mean(a),
            geometric_mean(b),
            geometric_mean(ratios),
            min(ratios),
            max(ratios),
            sum(r < 1 for r in ratios),
            *ratios,
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pairs", choices=(3, 4, 5), type=int, default=5)
    args = parser.parse_args()
    seeds = range(42, 42 + args.pairs)
    rows = list(compare(args.directory, seeds))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            *SHAPE,
            "pairs",
            "fallback_gkv_s",
            "sorted_gkv_s",
            "ratio_gm",
            "ratio_min",
            "ratio_max",
            "slower_pairs",
            *(f"ratio_{seed}" for seed in seeds),
        )
    )
    writer.writerows(rows)
