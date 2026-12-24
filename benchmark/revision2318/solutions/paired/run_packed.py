"""Compare a fixed packed-probe implementation with four explicit controls."""

import csv
import itertools
import math
import statistics

from prepare import DRIVER_REV, LOCK_CORE
from run_admission import MIXES, SEEDS, SIZES, check_api, parse
from run_common import Run

ARMS = ("cohort", "pack16", "pack16rw", "rw", "legacy")


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def grid():
    return itertools.product(("insert", "update", "read"), SIZES, (20, 10), SEEDS)


def jobs(seed):
    return tuple(ARMS[(seed + i) % len(ARMS)] for i in range(len(ARMS)))


def name(b, n, mix, seed, arm):
    return f"b{b}-n{n}-{mix}-{seed}-{arm}"


def read_group(folder, b, n, mix, seed):
    inputs, group = [], []
    for arm in ARMS:
        text = (folder / (name(b, n, mix, seed, arm) + ".stdout")).read_text()
        fp, m = parse(text, b, n, mix, "rw" if arm.endswith("rw") else arm)
        inputs.append(fp)
        workers = [line.split(",") for line in text.splitlines()[1:-1]]
        for role, label in enumerate(("read", "update", "insert")):
            rows = [x for x in workers if int(x[2]) == role]
            t = sorted(float(y) for x in rows for y in x[8:])
            assert len(t) == 200 * MIXES[mix][role] * n // 10
            group.append(
                dict(
                    batch=b,
                    workers=n,
                    mix=mix,
                    seed=seed,
                    arm=arm,
                    role=label,
                    calls=len(t),
                    p50_us=t[math.ceil(0.50 * len(t)) - 1],
                    p99_us=t[math.ceil(0.99 * len(t)) - 1],
                    max_us=t[-1],
                    loop_s=max(float(x[3]) for x in rows),
                    rate_gkv_s=m["rate"],
                )
            )
    assert all(fp == inputs[0] for fp in inputs), "unmatched worker inputs"
    return group


def summarize(rows):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in ("batch", "workers", "mix", "role"))
        group = groups.setdefault(key, {})
        pair = (r["seed"], r["arm"])
        assert pair not in group
        group[pair] = r
    assert len(groups) == 36
    for (b, n, mix, role), g in sorted(groups.items()):
        assert set(g) == set(itertools.product(SEEDS, ARMS))
        for control in ARMS:
            if control == "pack16":
                continue
            row = dict(
                batch=b, workers=n, mix=mix, role=role, control=control, N=len(SEEDS)
            )
            for k in ("p50_us", "p99_us", "max_us", "loop_s", "rate_gkv_s"):
                ratios = [g[s, "pack16"][k] / g[s, control][k] for s in SEEDS]
                assert all(math.isfinite(x) and x > 0 for x in ratios)
                row[k + "_gm"] = statistics.geometric_mean(ratios)
                row[k + "_min"] = min(ratios)
                row[k + "_max"] = max(ratios)
                row[k + "_higher"] = sum(x > 1 for x in ratios)
            yield row


def gates(job):
    job.call("pack16-lock", [job.root / "pack16-test", "--gtest_repeat=3"], timeout=240)
    assert job.text("pack16-lock").count("[  PASSED  ] 6 tests.") == 3
    for arm in ("pack16", "pack16rw"):
        for seed in (42, 43, 44):
            edge = f"{arm}-edge-{seed}"
            job.call(edge, [job.root / (arm + "-edge"), str(seed)], timeout=60)
            assert "EDGE PASS calls=49" in job.text(edge)
            for mix in MIXES:
                tag = f"{arm}-api-paper_{mix}-{seed}"
                # Keep HKV's real API lock on. The build flag selects the RW path.
                cmd = [
                    job.root / (arm + "-api"),
                    "256",
                    "20",
                    "paper_" + mix,
                    "32",
                    "triple",
                    str(seed),
                ]
                job.call(tag, cmd, timeout=90)
                check_api(job.text(tag), (job.out / (tag + ".stderr")).read_text(), mix)
    for tool in ("memcheck", "synccheck"):
        job.check_tool(tool, [job.root / "pack16-edge", "42"], {})
        assert "EDGE PASS calls=49" in job.text("pipeline-" + tool)


def main():
    job = Run(LOCK_CORE)
    assert job.meta["driver"] == DRIVER_REV
    expected = set(ARMS) | {"pack16-test"}
    for arm in ("pack16", "pack16rw"):
        expected.update([arm + "-edge", arm + "-api"])
    assert expected == set(job.meta["files"])
    gates(job)
    rows = []
    for mix, b, n, seed in grid():
        for arm in jobs(seed):
            job.call(
                name(b, n, mix, seed, arm),
                [job.root / arm, str(b), str(n), mix, str(seed)],
                timeout=120,
            )
        rows.extend(read_group(job.out, b, n, mix, seed))
    job.verify()
    assert len(rows) == 900
    write_rows(job.out / "roles.csv", rows)
    write_rows(job.out / "ratios.csv", list(summarize(rows)))


if __name__ == "__main__":
    main()
