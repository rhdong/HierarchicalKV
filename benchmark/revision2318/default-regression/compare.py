"""Report every cell, including slower ones. Higher PR/master throughput is better."""

import argparse
import csv
import itertools
import math
from pathlib import Path
from statistics import geometric_mean, median
import sys

OPS = ("find", "assign_scores", "insert_or_assign")
SHAPE = ("op", "dim", "load_pct", "distribution", "mode")
FIELDS = (
    "seed",
    *SHAPE,
    "initial_keys",
    "requests",
    "distinct",
    "misses",
    "fingerprint",
    "us0",
    "us1",
    "us2",
)
CELLS = {
    cell
    for cell in itertools.product(
        OPS,
        (16, 32, 64, 128),
        (25, 50, 90),
        ("uniform", "zipf"),
        ("unique", "nonunique"),
    )
    if cell[1] != 16 or cell[0] == "insert_or_assign"
}


def read(folder, arm, seed):
    stem = folder / f"{arm}-{seed}"
    candidates = [stem.with_suffix(s) for s in (".csv", ".stdout")]
    (source,) = [p for p in candidates if p.exists()]
    status = stem.with_suffix(".exit")
    if status.exists() and status.read_text().strip() != "0":
        raise ValueError(f"{stem} failed")
    if stem.with_suffix(".stderr").read_text().splitlines()[-1:] != ["PASS 120 cells"]:
        raise ValueError(f"{stem} incomplete")
    rows = {}
    with source.open() as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"bad header in {source}")
        for row in reader:
            key = (
                row["op"],
                int(row["dim"]),
                int(row["load_pct"]),
                row["distribution"],
                row["mode"],
            )
            n, distinct = int(row["requests"]), int(row["distinct"])
            times = [float(row[k]) for k in FIELDS[-3:]]
            if (
                None in row
                or key not in CELLS
                or key in rows
                or int(row["seed"]) != seed
                or int(row["initial_keys"]) != (1 << 20) * key[2] // 100
                or n != 7 * 65536
                or int(row["misses"]) != 7 * 1024
                or not 7 * 1024 < distinct <= n
                or (distinct == n) != (key[-1] == "unique")
                or not all(math.isfinite(x) and x > 0 for x in times)
            ):
                raise ValueError(f"invalid sample {key} in {source}")
            rows[key] = ((int(row["fingerprint"]), distinct), n / median(times) / 1000)
    if rows.keys() != CELLS:
        raise ValueError(f"incomplete matrix in {source}")
    return rows


def compare(folder, seeds):
    samples = {key: [] for key in CELLS}
    for seed in seeds:
        base, trial = (read(folder, arm, seed) for arm in ("master", "pr"))
        for key in CELLS:
            (inputs, a), (other, b) = base[key], trial[key]
            if inputs != other:
                raise ValueError(f"unmatched input {seed} {key}")
            samples[key].append((a, b, b / a))
    for key, pairs in sorted(samples.items()):
        a, b, ratios = zip(*pairs)
        yield [
            *key,
            len(pairs),
            geometric_mean(a),
            geometric_mean(b),
            geometric_mean(ratios),
            min(ratios),
            max(ratios),
            sum(v < 1 for v in ratios),
            *ratios,
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pairs", choices=(3, 4, 5), type=int, default=5)
    args = parser.parse_args()
    seeds = range(42, 42 + args.pairs)
    results = list(compare(args.directory, seeds))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            *SHAPE,
            "pairs",
            "master_gkv_s",
            "pr_gkv_s",
            "ratio_gm",
            "ratio_min",
            "ratio_max",
            "slower_pairs",
            *(f"ratio_{s}" for s in seeds),
        )
    )
    writer.writerows(results)
