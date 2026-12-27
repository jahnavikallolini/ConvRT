#!/usr/bin/env python3
"""Replicates one interleaved comparison over independent processes (standard library only).

Two executors of one process keep their buffers for the whole run, so the memory placement of a process favours the same candidate in every round, and a bootstrap
over the rounds of one process does not see that variation. Here every process contributes one number per candidate (its median same-round ratio); the summary is the
median over processes with their full range and a bootstrap 95% interval over PROCESSES. The complete reports are stored in the output file.

    python benchmarks/phase12_replicate.py --processes 9 --rounds 12 --affinity 4 --output out.json --config "NAME=conv:gemm:..." --config ...
"""
import argparse
import json
import os
import random
import statistics as st
import subprocess
import tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--exe", default="build/release/convrt_interleaved_bench.exe")
ap.add_argument("--processes", type=int, default=9)
ap.add_argument("--rounds", type=int, default=12)
ap.add_argument("--affinity", default="0")
ap.add_argument("--output", required=True)
ap.add_argument("--config", action="append", required=True)
a = ap.parse_args()
reports = []
with tempfile.TemporaryDirectory() as tmp:
    for i in range(a.processes):
        f = os.path.join(tmp, f"{i}.json")
        # rotate the candidates after the baseline so that construction order (hence heap placement) differs between processes as well
        c = a.config[:1] + a.config[1:][i % (len(a.config) - 1):] + a.config[1:][:i % (len(a.config) - 1)]
        subprocess.run([os.path.abspath(a.exe), "--rounds", str(a.rounds), "--warmup", "1", "--affinity", a.affinity, "--output", f] + [x for k in c for x in ("--config", k)], check=True, stdout=subprocess.DEVNULL)
        reports.append(json.load(open(f, encoding="utf-8")))
names = [c.split("=")[0] for c in a.config]
samples = [{b["name"]: b["samples_ms"] for b in r["backends"]} for r in reports]
rng = random.Random(1)
summary = []
print(f"{a.output}: {a.processes} processes x {a.rounds} rounds, affinity {a.affinity}")
for base in names:
    for cand in names:
        if base == cand:
            continue
        per = [st.median(x / y for x, y in zip(s[base], s[cand])) for s in samples]
        boots = sorted(st.median(rng.choices(per, k=len(per))) for _ in range(4000))
        e = {"baseline": base, "candidate": cand, "speedup_median_over_processes": round(st.median(per), 4), "ci95_over_processes": [round(boots[100], 4), round(boots[3899], 4)], "per_process": [round(p, 4) for p in per]}
        summary.append(e)
        if names.index(base) < names.index(cand):
            print(f"  {cand:24s} vs {base:18s} {e['speedup_median_over_processes']:.3f}x [{e['ci95_over_processes'][0]:.3f}, {e['ci95_over_processes'][1]:.3f}]  range {min(per):.3f}..{max(per):.3f}")
medians = {n: round(st.median(v for s in samples for v in s[n]), 3) for n in names}
print("  pooled median ms:", medians)
json.dump({"schema": "convrt-replicated-interleaved-1", "processes": a.processes, "rounds_per_process": a.rounds, "affinity": a.affinity, "pooled_median_ms": medians, "summary": summary, "process_reports": reports},
          open(a.output, "w", encoding="utf-8", newline="\n"), indent=1)
