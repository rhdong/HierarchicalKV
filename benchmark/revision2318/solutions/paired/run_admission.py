"""Replay the measured, fixed four-policy comparison. No per-cell policy selection."""

import csv
import itertools
import math
import statistics
import sys

from prepare import LOCK_CORE
from run_common import Run, write

SIZES = (65536, 1048576)
MIXES = {"read": (8, 1, 1), "update": (4, 5, 1), "insert": (4, 2, 4)}
POLICIES = ("legacy", "rw", "fifo", "cohort")
SEEDS = range(42, 47)


def label(batch, workers, mix, seed, arm):
    return f"b{batch}-n{workers}-{mix}-{seed}-{arm}"


def parse(text, batch, workers, mix, arm):
    lines = text.splitlines()
    assert len(lines) == workers + 2
    state, count, checked, bad = lines[0].split(",")
    assert state == "STATE" and count == checked and bad == "0"
    fingerprint = []
    roles = [0] * 3
    reads = []
    elapsed = []
    for i, line in enumerate(lines[1:-1]):
        cols = line.split(",")
        assert cols[:2] == ["WORKER", str(i)] and len(cols) == 208
        role = int(cols[2])
        assert 0 <= role <= 2
        roles[role] += 1
        elapsed.append(float(cols[3]))
        samples = list(map(float, cols[8:]))
        assert all(math.isfinite(t) and t > 0 for t in samples)
        assert int(cols[6]) == (4 * batch if role == 0 else 0)
        assert 0 <= int(cols[7]) <= int(cols[6])
        fingerprint.append((role, cols[4], cols[5]))
        if role == 0:
            reads.extend(samples)
    assert roles == [k * workers // 10 for k in MIXES[mix]]
    end = lines[-1].split(",")
    calls = workers * batch * 200
    assert end[:4] == ["rw" if arm == "rw" else "triple", mix, str(workers), str(calls)]
    assert all(math.isfinite(t) and t > 0 for t in elapsed)
    rate = calls / max(elapsed) / 1e9
    assert math.isclose(rate, float(end[5]), rel_tol=1e-5)
    reads.sort()
    return fingerprint, dict(
        rate=rate,
        p50=reads[math.ceil(0.50 * len(reads)) - 1],
        p99=reads[math.ceil(0.99 * len(reads)) - 1],
    )


def stage_rows(stderr, stdout, batch, mix, arm):
    """Check each diagnostic interval against its own timed worker call."""
    workers = [row.split(",") for row in stdout.splitlines()[1:-1]]
    calls = {}
    for line in stderr.splitlines():
        if not line.startswith("DIAG,"):
            continue
        cols = line.split(",")
        worker, role, idx = map(int, cols[1:4])
        assert 0 <= worker < len(workers) and 0 <= idx < 200
        assert int(workers[worker][2]) == role
        assert (worker, idx) not in calls
        v = list(map(float, cols[4:]))
        assert len(v) == 5 and all(math.isfinite(t) for t in v)
        assert abs(sum(v[1:]) - v[0]) < 0.01
        assert abs(float(workers[worker][8 + idx]) - v[0]) < 0.01
        calls[worker, idx] = v
    assert len(calls) == 200 * len(workers)
    for role in range(3):
        rows = [v for (i, _), v in calls.items() if int(workers[i][2]) == role]
        rows.sort(key=lambda x: x[0])
        tail = rows[math.ceil(0.99 * len(rows)) - 1 :]
        total = sum(x[0] for x in tail)
        yield dict(
            batch=batch,
            mix=mix,
            arm=arm,
            role=role,
            independent_N=1,
            calls=len(rows),
            p99_us=tail[0][0],
            tail_admission_fraction=sum(x[1] for x in tail) / total,
            tail_host_reservation_fraction=sum(x[2] for x in tail) / total,
            tail_device_acquire_and_sync_fraction=sum(x[3] for x in tail) / total,
            tail_remaining_API_and_sync_fraction=sum(x[4] for x in tail) / total,
        )


def summarize(folder):
    comparisons = []
    for batch, n, mix, seed in itertools.product(SIZES, [10, 20], MIXES, SEEDS):
        results = {}
        query = None
        for arm in POLICIES:
            name = label(batch, n, mix, seed, arm)
            fp, result = parse(
                (folder / (name + ".stdout")).read_text(), batch, n, mix, arm
            )
            if query is None:
                query = fp
            assert fp == query, "unmatched inputs for " + name
            results[arm] = result
        for arm in POLICIES[:-1]:
            x = results["cohort"]
            y = results[arm]
            comparisons.append(
                dict(
                    batch=batch,
                    workers=n,
                    mix=mix,
                    seed=seed,
                    control=arm,
                    p50_time_ratio=x["p50"] / y["p50"],
                    p99_time_ratio=x["p99"] / y["p99"],
                    throughput_ratio=x["rate"] / y["rate"],
                )
            )
    return comparisons


def check_api(text, stderr, mix):
    (row,) = [line for line in text.splitlines() if line.startswith("AE2,")]
    assert row.split(",")[:3] == ["AE2", "triple_group", "paper_" + mix]
    fields = dict(item.split("=", 1) for item in row.split(",")[3:])
    expected = MIXES[mix][0] * 2 * 32
    assert (
        fields["errors"] == "0"
        and fields["batch"] == "256"
        and fields["threads"] == "20"
    )
    assert int(fields["read_batches"]) == expected
    assert int(fields["checked_full_return"]) == 256 * expected
    assert 0 < int(fields["hits_full_return"]) <= 256 * expected
    assert "complete_vectors=PASS" in stderr


def main():
    job = Run(LOCK_CORE)

    def test(arm, count):
        job.call(arm, [job.root / arm, "--gtest_repeat=3"], timeout=240)
        if job.text(arm).count(f"[  PASSED  ] {count} tests.") != 3:
            raise RuntimeError("expected full regression coverage for " + arm)

    test("cohort-test", 6)
    test("fifo-test", 6)
    for seed, mix in itertools.product(SEEDS, MIXES):
        name = f"api-{mix}-{seed}"
        job.call(
            name,
            [
                job.root / "cohort-api",
                "256",
                "20",
                "paper_" + mix,
                "32",
                "triple",
                str(seed),
            ],
            timeout=60,
        )
        check_api(job.text(name), (job.out / (name + ".stderr")).read_text(), mix)

    diagnostics = []

    def measure(batch, n, mix, seed, arm, diagnostic=False):
        prefix = "diag-" if diagnostic else ""
        name = prefix + label(batch, n, mix, seed, arm)
        job.call(
            name,
            [job.root / (prefix + arm), str(batch), str(n), mix, str(seed)],
            timeout=120,
        )
        fp, measurements = parse(job.text(name), batch, n, mix, arm)
        text = (job.out / (name + ".stderr")).read_text()
        if not diagnostic and "DIAG," in text:
            raise ValueError("diagnostic output in timed run: " + name)
        if diagnostic:
            diagnostics.extend(stage_rows(text, job.text(name), batch, mix, arm))
        return fp, measurements["p99"]

    # Preserve seed 42 as the first observation, not an extra sample.
    pilot = {}
    for batch, mix in itertools.product(SIZES, ["insert", "update"]):
        for arm in ("legacy", "fifo", "cohort"):
            measure(batch, 20, mix, 42, arm, diagnostic=True)
        values = {}
        inputs = []
        for arm in POLICIES:
            fp, values[arm] = measure(batch, 20, mix, 42, arm)
            inputs.append(fp)
        assert all(fp == inputs[0] for fp in inputs)
        pilot[f"{batch}-{mix}"] = values
    write(job.out / "pilot.json", pilot)
    write(job.out / "diagnostics.json", diagnostics)
    if not any(r["cohort"] < max(r["fifo"], r["legacy"]) for r in pilot.values()):
        sys.exit("No pilot improvement. Pilot outputs are not a full comparison.")
    for seed, batch, n, mix in itertools.product(SEEDS, SIZES, [10, 20], MIXES):
        if seed == 42 and n == 20 and mix in ("insert", "update"):
            continue
        for i in range(4):
            measure(batch, n, mix, seed, POLICIES[(seed + i) % 4])

    job.verify()
    pairs = summarize(job.out)
    assert len(pairs) == 180
    with (job.out / "pairs.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=pairs[0])
        w.writeheader()
        w.writerows(pairs)
    cells = []
    for key, items in itertools.groupby(
        pairs, lambda r: (r["batch"], r["workers"], r["mix"])
    ):
        group = list(items)
        for control in POLICIES[:-1]:
            subset = [r for r in group if r["control"] == control]
            assert len(subset) == len(SEEDS)
            cells.append(
                dict(
                    batch=key[0],
                    workers=key[1],
                    mix=key[2],
                    control=control,
                    N=len(SEEDS),
                    **{
                        k: statistics.geometric_mean(r[k] for r in subset)
                        for k in (
                            "p50_time_ratio",
                            "p99_time_ratio",
                            "throughput_ratio",
                        )
                    },
                )
            )
    write(job.out / "cells.json", cells)


if __name__ == "__main__":
    main()
