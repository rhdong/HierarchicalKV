#!/usr/bin/env python3
"""Summarize one harvested AE1 run: gates, per-cell paired ratios vs the
fastest fixed HugeCTR control, absolute per-batch times, diagnostic phases.

Ratios are throughput ratios (HugeCTR time / arm time) per seed; the cell value
is their geometric mean over the run's seeds, with the min-max of the per-seed
ratios. Instrumented diagnostic timings are labeled and never mixed in.
"""
import argparse
import json
import math
from pathlib import Path
import statistics

PRIMARY = ("single", "dual", "tbe")


def gm(values):
    return math.exp(statistics.mean(math.log(v) for v in values))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("--out", type=Path, required=True, help="prefix for .json and .md")
    a = p.parse_args()
    ev = a.evidence
    steps = {f.stem: f.read_text().strip() for f in sorted((ev / "steps").glob("*.exit"))}
    result = dict(evidence=str(ev), steps=steps, config=json.loads((ev / "config.json").read_text()))
    q = ev / "qualification"
    if (q / "qualification.json").is_file():
        qual = json.loads((q / "qualification.json").read_text())
        val = json.loads((q / "overlay-validation/validation.json").read_text())
        result["qualification"] = dict(pass_all=qual["pass_all"], cells=len(qual["covered_cells"]),
            gpu_uuid=qual["gpu_uuid"], validation_pass=val["pass_all"],
            sanitizers=val["sanitizers"], fused_regressions=val.get("fused_regressions", "nine run"),
            single_module=val.get("single_module", "libhkv2318_overlay.so"))
    m = ev / "measurements"
    cells, budgets = [], {}
    if (m / "summary.json").is_file():
        summary = json.loads((m / "summary.json").read_text())
        rows = {(r["budget_MiB"], r["workload"], r["arm"]): r for r in summary}
        for (d, w, arm), r in sorted(rows.items()):
            if arm != "single":
                continue
            cell = dict(budget_MiB=d, workload=w, fastest_hugectr=r["fastest_fixed_hugectr_arm"],
                        independent_N=r["independent_N"], seeds=r["seeds"], arms={})
            for name in sorted({k[2] for k in rows if k[:2] == (d, w)}):
                x = rows[d, w, name]
                cell["arms"][name] = dict(
                    mean_batch_ms=x["mean_batch_ms"],
                    mean_64_batch_total_ms=x["mean_64_batch_total_service_s"] * 1000,
                    gm_vs_fastest_hugectr=x["paired_throughput_gm_vs_fastest_hugectr"],
                    min_ratio=min(x["per_seed_ratio_vs_fastest_hugectr"]),
                    max_ratio=max(x["per_seed_ratio_vs_fastest_hugectr"]),
                    slower_than_fastest_hugectr=x["slower_than_fastest_hugectr"])
            cells.append(cell)
        for f in sorted(m.glob("*-budget.stdout")):
            b = json.loads(f.read_text())
            arm = f.name.rsplit("-", 4)[0]
            key = arm
            budgets[key] = max(budgets.get(key, 0), b["working_charge_bytes"] / b["working_budget_bytes"])
        proofs = json.loads((m / "dual-pool-proofs.json").read_text())
        result["dual_pool_proofs"] = len(proofs)
    result["cells"] = cells
    result["max_budget_fraction_by_arm"] = budgets
    d = ev / "diagnostic/diagnostic.json"
    if d.is_file():
        result["diagnostic"] = json.loads(d.read_text())
    a.out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")

    lines = [f"# AE1 run summary ({ev})", "",
             "Steps: " + ", ".join(f"{k}={v}" for k, v in steps.items()), ""]
    if "qualification" in result:
        lines += ["Qualification: " + json.dumps(result["qualification"]), ""]
    if cells:
        lines += ["| budget | workload | N | fastest HugeCTR ms/batch | single/H (range) | dual/H (range) | tbe/H (range) | single, dual, tbe ms/batch |",
                  "|---|---|---|---|---|---|---|---|"]
        for c in cells:
            h = c["arms"][c["fastest_hugectr"]]
            def r(arm):
                x = c["arms"][arm]
                return f"{x['gm_vs_fastest_hugectr']:.3f} ({x['min_ratio']:.3f}-{x['max_ratio']:.3f})"
            ms = ", ".join(f"{c['arms'][arm]['mean_batch_ms']:.3f}" for arm in PRIMARY)
            lines.append(f"| {c['budget_MiB']} | {c['workload']} | {c['independent_N']} | "
                         f"{c['fastest_hugectr']} {h['mean_batch_ms']:.3f} | {r('single')} | {r('dual')} | "
                         f"{r('tbe')} | {ms} |")
        lines += ["", "All arms, mean ms/batch: " + "; ".join(
            f"{c['budget_MiB']}/{c['workload']}: " + ", ".join(
                f"{k} {v['mean_batch_ms']:.3f}" for k, v in c["arms"].items()) for c in cells), ""]
        lines += ["Max working-budget fraction by arm: " + ", ".join(
            f"{k} {v:.3f}" for k, v in sorted(budgets.items())), ""]
    if "diagnostic" in result:
        lines += ["Diagnostic (instrumented, CUDA events; not a measured sample), median ms per batch:", "",
                  "| budget | workload | seed | read | upsert | d2h | gpu span | d2h end after upsert | host call | instrumented service |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for x in result["diagnostic"]["processes"]:
            md = x["median_ms"]
            lines.append(f"| {x['budget_MiB']} | {x['workload']} | {x['seed']} | {md['read_ms']:.3f} | "
                         f"{md['upsert_ms']:.3f} | {md['d2h_ms']:.3f} | {md['gpu_span_ms']:.3f} | "
                         f"{md['d2h_end_after_upsert_ms']:.3f} | {md['host_call_ms']:.3f} | "
                         f"{x['instrumented_mean_batch_ms']:.3f} |")
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(a.out.with_suffix(".md").read_text())


if __name__ == "__main__":
    main()
