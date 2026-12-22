"""Check the archived paired summaries without a CUDA runtime."""

from collections import defaultdict
import csv
import itertools
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parent / "results"
SEEDS = set(range(42, 47))


def groups(file, keys):
    result = defaultdict(list)
    with (ROOT / file).open(newline="") as stream:
        for r in csv.DictReader(stream):
            result[tuple(r[k] for k in keys.split())].append(r)
    return result


def check_set(pairs, expected):
    if pairs.keys() != expected:
        raise ValueError("unexpected coverage")
    for k, group in pairs.items():
        seeds = [int(x["seed"]) for x in group]
        if len(seeds) != 5 or set(seeds) != SEEDS:
            raise ValueError(f"bad seeds in {k}")


def equal(observed, expected):
    if not math.isfinite(float(observed)) or not math.isclose(
        float(observed), expected, rel_tol=1e-9
    ):
        raise ValueError(f"{observed} vs {expected}")


def summary(data, key):
    rows = data[key]
    if len(rows) != 1 or rows[0]["independent_N"] != "5":
        raise ValueError(f"bad summary for {key}")
    return rows[0]


def paired(group, field, row, loss_field=None):
    values = [float(x[field]) for x in group]
    equal(row[field + "_gm"], st.geometric_mean(values))
    equal(row[field + "_min"], min(values))
    equal(row[field + "_max"], max(values))
    if loss_field:
        equal(row[loss_field], sum(v < 1 for v in values))
    else:
        equal(row[field + "_above1"], sum(v > 1 for v in values))


def main():
    keys = "budget_MiB workload"
    data = groups("service.csv", keys)
    sums = groups("service-cells.csv", keys)
    check_set(
        data, set(itertools.product(["384", "512"], ["uniform", "zipf", "shift"]))
    )
    if data.keys() != sums.keys():
        raise ValueError("service coverage")
    for key, group in sorted(data.items()):
        row = summary(sums, key)
        for r in group:
            if any(float(r[x + "_s"]) <= 0 for x in ("candidate", "C8", "HugeCTR")):
                raise ValueError("bad time")
            for ref in ["C8", "HugeCTR"]:
                equal(
                    r["throughput_vs_" + ref],
                    float(r[ref + "_s"]) / float(r["candidate_s"]),
                )
        for arm in ["candidate", "C8", "HugeCTR"]:
            equal(row[arm + "_mean_s"], st.mean(float(r[arm + "_s"]) for r in group))
        for ref in ["C8", "HugeCTR"]:
            paired(group, "throughput_vs_" + ref, row, "losses_vs_" + ref)
        print(*key, "throughput vs HugeCTR", row["throughput_vs_HugeCTR_gm"])
    keys = "batch workers mix control"
    data = groups("admission.csv", keys)
    sums = groups("admission-cells.csv", keys)
    check_set(
        data,
        set(
            itertools.product(
                ["65536", "1048576"],
                ["10", "20"],
                ["read", "update", "insert"],
                ["legacy", "fifo", "rw"],
            )
        ),
    )
    if data.keys() != sums.keys():
        raise ValueError("admission coverage")
    improved = defaultdict(int)
    for key, group in sorted(data.items()):
        row = summary(sums, key)
        for field in ["throughput_ratio", "p99_time_ratio", "p50_time_ratio"]:
            paired(group, field, row)
        improved[key[-1]] += int(float(row["p99_time_ratio_gm"]) < 1)
    print("cells with lower p99, out of 12:", dict(improved))
    check_set(
        groups("fifo-retention.csv", "geometry policy"),
        set(itertools.product(["single", "dual", "wide"], ["lru", "counter"])),
    )
    fifo = groups("fifo-controls.csv", "batch workers mix numerator denominator")
    if len(fifo) != 34:
        raise ValueError("FIFO comparison coverage")
    check_set(fifo, set(fifo))


if __name__ == "__main__":
    main()
