#!/usr/bin/env python3
"""Paired analysis of the Phase 12 reports (standard library only); writes phase12_summary.json.

Input: reports of `convrt_interleaved_bench --config ...` (end to end; with --node-times also the Conv phases) and of
`convrt_gemm_bench --experiment phase12-*` (isolated GEMM). For every candidate: mean, median, P90, P95, stddev, and the median over rounds of
baseline/candidate in the same round with a bootstrap 95% confidence interval. ALL rounds are used; nothing is filtered or trimmed.

    python benchmarks/phase12_analyze.py benchmarks/results/phase12_*.json [--summary out.json] [--baseline NAME]
"""
import argparse
import json
import math
import os
import random
import statistics as st


def ratio(base, cand, rng, n=2000):
    r = [b / c for b, c in zip(base, cand)]
    boots = sorted(st.median(rng.choices(r, k=len(r))) for _ in range(n))
    return {"paired_speedup": round(st.median(r), 4), "ci95": [round(boots[int(0.025 * n)], 4), round(boots[int(0.975 * n) - 1], 4)], "faster_rounds": sum(x > 1 for x in r), "rounds": len(r)}


def stats(v):
    s = sorted(v)
    rank = lambda q: s[max(0, math.ceil(q * len(s)) - 1)]
    return {"mean_ms": round(st.mean(s), 3), "median_ms": round(st.median(s), 3), "p90_ms": round(rank(0.9), 3) if len(s) >= 10 else None, "p95_ms": round(rank(0.95), 3) if len(s) >= 20 else None,
            "stddev_ms": round(st.stdev(s), 3), "min_ms": round(s[0], 3), "throughput_per_s": round(1000 * len(s) / sum(s), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--summary")
    ap.add_argument("--baseline", help="candidate name to use as the baseline instead of the first one")
    a = ap.parse_args()
    rng = random.Random(1)
    out = {"schema": "convrt-phase12-summary-1", "method": "median of same-round baseline/candidate ratios, bootstrap 95% CI (2000 resamples, seed 1), all rounds used", "reports": []}
    for path in a.reports:
        d = json.load(open(path, encoding="utf-8"))
        if "candidates" in d:
            rows, series = [c for c in d["candidates"] if c["ok"]], {"isolated_gemm": "network_samples_ms"}
        elif d.get("schema") == "convrt-interleaved-1":
            rows = d["backends"]
            series = {"end_to_end": "samples_ms"}
            if d.get("node_times_enabled"):
                series = {"end_to_end_profiled": "samples_ms", "conv_nodes": "conv_total_samples_ms", "conv_gemm": "conv_gemm_samples_ms", "conv_panel_or_im2col": "conv_panel_samples_ms"}
        else:
            continue
        base = next((r for r in rows if r["name"] == a.baseline), rows[0])
        rep = {"file": os.path.basename(path), "baseline": base["name"], "series": {}}
        print(f"\n{path}  (baseline: {base['name']})")
        for label, key in series.items():
            rep["series"][label] = {}
            print(f"  {label}\n    {'candidate':34s} {'mean':>8s} {'median':>8s} {'p95':>8s} {'sd':>7s}   paired speedup [95% CI]   faster")
            for r in rows:
                e = {**stats(r[key]), **ratio(base[key], r[key], rng)}
                rep["series"][label][r["name"]] = e
                print(f"    {r['name']:34s} {e['mean_ms']:8.2f} {e['median_ms']:8.2f} {e['p95_ms'] if e['p95_ms'] is not None else float('nan'):8.2f} {e['stddev_ms']:7.2f}   {e['paired_speedup']:.3f}x [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}]   {e['faster_rounds']}/{e['rounds']}")
        out["reports"].append(rep)
    if a.summary:
        json.dump(out, open(a.summary, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
