#!/usr/bin/env python3
"""Phase 10 audit of the paired analysis (standard library only). Rules are declared here, before looking at any ratio:

  all        every round
  baseline   rounds whose BASELINE time is < 200 ms (the rule used by analyze_interleaved.py --fast-below 200; asymmetric)
  sym-fast   rounds in which EVERY backend ran < 200 ms          (machine state decided by all backends of the round)
  sym-slow   rounds in which EVERY backend ran >= 200 ms
  sym-clean  rounds with max(backend times)/min(backend times) <= 1.25 (no power-state flip inside the round), any state

The last four use all backends symmetrically, so a candidate cannot be favoured by which rounds survive.
Each row: number of rounds, median of paired ratios baseline/backend, bootstrap 95% CI of that median, ratio of medians, ratio of means.
    python benchmarks/audit_interleaved.py report.json [--bootstrap 5000]
"""
import argparse, json, random, statistics as st

def ci(v, n, rng):
    m = sorted(st.median([rng.choice(v) for _ in v]) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n) - 1]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("report"); ap.add_argument("--bootstrap", type=int, default=5000)
    a = ap.parse_args()
    d = json.load(open(a.report, encoding="utf-8")); b = d["backends"]; S = [x["samples_ms"] for x in b]; n = len(S[0])
    rules = {
        "all": lambda i: True,
        "baseline<200": lambda i: S[0][i] < 200,
        "sym-fast": lambda i: all(s[i] < 200 for s in S),
        "sym-slow": lambda i: all(s[i] >= 200 for s in S),
        "sym-clean": lambda i: max(s[i] for s in S) / min(s[i] for s in S) <= 1.25,
    }
    rng = random.Random(7)
    print(f"{a.report}  ({n} rounds, {len(S)} backends)")
    for rn, f in rules.items():
        keep = [i for i in range(n) if f(i)]
        if len(keep) < 20: print(f"  [{rn}] only {len(keep)} rounds, skipped"); continue
        print(f"  [{rn}] {len(keep)} rounds")
        for k in range(1, len(S)):
            r = [S[0][i] / S[k][i] for i in keep]; lo, hi = ci(r, a.bootstrap, rng)
            rm = st.median([S[0][i] for i in keep]) / st.median([S[k][i] for i in keep])
            rmean = st.mean([S[0][i] for i in keep]) / st.mean([S[k][i] for i in keep])
            line = f"     {b[k]['name'][:40]:40s} median ratio {st.median(r):.4f} CI [{lo:.4f},{hi:.4f}]  ratio of medians {rm:.4f}  ratio of means {rmean:.4f}"
            if "maxpool_node_samples_ms" in b[k]:
                P = [x["maxpool_node_samples_ms"] for x in b]
                pr = [P[0][i] / P[k][i] for i in keep]; plo, phi = ci(pr, a.bootstrap, rng)
                share = st.median([P[0][i] / S[0][i] for i in keep])
                # prediction from the node time alone: base / (base - (pool0 - poolk)), per round
                pred = [S[0][i] / (S[0][i] - (P[0][i] - P[k][i])) for i in keep]
                bound = [1 / (1 - P[0][i] / S[0][i]) for i in keep]
                line += (f"\n        node speedup {st.median(pr):.2f}x [{plo:.2f},{phi:.2f}]; MaxPool share {100*share:.2f}%; "
                         f"node-implied end-to-end {st.median(pred):.4f}; Amdahl bound (MaxPool -> 0) {st.median(bound):.4f}")
            print(line)

if __name__ == "__main__": main()
