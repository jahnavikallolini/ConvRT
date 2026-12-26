#!/usr/bin/env python3
"""Paired analysis of a convrt_interleaved_bench report (standard library only).

For every backend: the median over rounds of baseline_ms / backend_ms (backend 0 is the baseline), with a bootstrap 95% confidence interval of that
median. With --fast-below MS only rounds whose *baseline* time is below MS are used: the test laptop switches between a fast and a slow power
state, and this selects the rounds that ran in the fast state (the choice is made from the baseline alone, so it cannot favour a candidate).
If the report has MaxPool node samples they are analysed the same way.

    python benchmarks/analyze_interleaved.py report.json [--fast-below 200] [--bootstrap 4000]
"""
import argparse
import json
import random
import statistics


def med(v):
    return statistics.median(v)


def boot_ci(ratios, n, rng):
    meds = sorted(med([rng.choice(ratios) for _ in ratios]) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--fast-below", type=float, default=None, help="keep only rounds whose baseline end-to-end time is below this many ms")
    ap.add_argument("--bootstrap", type=int, default=4000)
    args = ap.parse_args()
    d = json.load(open(args.report, encoding="utf-8"))
    b = d["backends"]
    base = b[0]["samples_ms"]
    keep = [i for i, v in enumerate(base) if args.fast_below is None or v < args.fast_below]
    rng = random.Random(1)
    print(f"{args.report}: {len(keep)} of {len(base)} rounds used" + (f" (baseline < {args.fast_below} ms)" if args.fast_below else ""))
    for x in b:
        s = [x["samples_ms"][i] for i in keep]
        r = [base[i] / x["samples_ms"][i] for i in keep]
        lo, hi = boot_ci(r, args.bootstrap, rng)
        print(f"  {x['name']:48s} end-to-end median {med(s):8.2f} ms  mean {statistics.mean(s):8.2f}  paired speedup {med(r):.4f}x  95% CI [{lo:.4f}, {hi:.4f}]")
        if "maxpool_node_samples_ms" in x:
            ps = [x["maxpool_node_samples_ms"][i] for i in keep]
            pr = [b[0]["maxpool_node_samples_ms"][i] / x["maxpool_node_samples_ms"][i] for i in keep]
            lo, hi = boot_ci(pr, args.bootstrap, rng)
            saved = med([b[0]["maxpool_node_samples_ms"][i] - x["maxpool_node_samples_ms"][i] for i in keep])
            share = med([b[0]["maxpool_node_samples_ms"][i] / base[i] for i in keep])
            print(f"      MaxPool node median {med(ps):.4f} ms; paired node speedup {med(pr):.2f}x [{lo:.2f}, {hi:.2f}]; saves {saved:.3f} ms per run; baseline MaxPool share of the run {100*share:.2f}%")


if __name__ == "__main__":
    main()
