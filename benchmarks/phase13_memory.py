#!/usr/bin/env python3
"""Phase 13: separate intermediate buffers against the planned arena (standard library only, Windows).

Buffer placement is exactly what this phase changes and it is fixed for the lifetime of a process, so a process is ONE sample: every process contributes one median
paired ratio per stack, and the summary is the median over processes, the range and a bootstrap 95% interval over PROCESSES.

    python benchmarks/phase13_memory.py steady  --affinity 4 --burst 1 --output out.json    # interleaved latency (convrt_interleaved_bench), 4 stacks x 2 strategies
    python benchmarks/phase13_memory.py startup --affinity 4 --output out.json              # creation, first inference, process memory (convrt_benchmark), one fresh process per sample
    python benchmarks/phase13_memory.py recheck --affinity 4 --reference-build DIR --output out.json    # the Phase 12 comparison, with the build in DIR and the current one alternating

--burst N: N untimed runs of the same executor before each timed one. 0 = every run finds the caches filled by the other executors; 1 = by its own previous run.
Before every process the CPU load of the rest of the system is sampled for half a second and stored with the power state, so that interference is visible in the report.
"""
import argparse
import ctypes
import json
import os
import random
import statistics as st
import subprocess
import tempfile
import time
from ctypes import wintypes

STACKS = {  # name: (convrt_interleaved_bench spec, convrt_benchmark options)
    "im2col_avx2": ("im2col:avx2:6,128,512,16", ["--conv", "im2col", "--im2col", "optimised", "--gemm", "avx2"]),
    "fused_avx2": ("fused:avx2:6,128,512,16", ["--conv", "fused", "--gemm", "avx2"]),
    "im2col_fma": ("im2col:avx2fma:6,128,512,16", ["--conv", "im2col", "--im2col", "optimised", "--gemm", "avx2fma"]),
    "fused_fma": ("fused:avx2fma:6,128,512,16", ["--conv", "fused", "--gemm", "avx2fma"]),
}
MODES = ("separate", "planned")

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=("steady", "startup", "recheck"))
ap.add_argument("--build", default="build/release")
ap.add_argument("--reference-build", help="recheck: directory with the other convrt_interleaved_bench.exe")
ap.add_argument("--processes", type=int, default=8)
ap.add_argument("--rounds", type=int, default=8)
ap.add_argument("--burst", type=int, default=0)
ap.add_argument("--affinity", type=lambda s: int(s, 0), default=0)
ap.add_argument("--output", required=True)
a = ap.parse_args()
rng = random.Random(13)


def boot(values):
    b = sorted(st.median(rng.choices(values, k=len(values))) for _ in range(4000))
    return [round(b[100], 4), round(b[3899], 4)]


def busy_percent(seconds=0.5):
    """CPU load of the whole machine (percent of all logical processors) while this script sleeps."""
    def times():
        t = [wintypes.FILETIME() for _ in range(3)]
        ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref, t))
        return [x.dwHighDateTime << 32 | x.dwLowDateTime for x in t]  # idle, kernel (including idle), user
    t0 = times()
    time.sleep(seconds)
    idle, kernel, user = (b - x for x, b in zip(t0, times()))
    return round(100.0 * (1 - idle / (kernel + user)), 1)


def on_ac():
    b = (ctypes.c_ubyte * 12)()
    ctypes.windll.kernel32.GetSystemPowerStatus(b)
    return b[0] == 1


machine = []


def execute(cmd, output):
    machine.append({"background_cpu_percent": busy_percent(), "on_ac_power": on_ac()})
    subprocess.run([os.path.abspath(cmd[0])] + cmd[1:] + ["--output", output], check=True, stdout=subprocess.DEVNULL)
    return json.load(open(output, encoding="utf-8"))


def interleaved(build, configs, output):
    return execute([f"{build}/convrt_interleaved_bench.exe", "--rounds", str(a.rounds), "--warmup", "1", "--affinity", str(a.affinity)] + (["--burst", str(a.burst)] if a.burst else [])
                   + [x for c in configs for x in ("--config", c)], output)


def summary(values, digits=4):
    return {"median": round(st.median(values), digits), "mean": round(st.fmean(values), digits), "min": round(min(values), digits), "max": round(max(values), digits)}


out = {"schema": "convrt-phase13-memory-1", "what": a.what, "affinity": a.affinity, "processes": a.processes}
with tempfile.TemporaryDirectory() as tmp:
    if a.what == "steady":
        reports = []
        for i in range(a.processes):
            # construction order (heap placement) varies: stacks rotate within the non-FMA and the FMA pair, and the strategy that comes first alternates
            order = []
            for pair in (("im2col_avx2", "fused_avx2"), ("im2col_fma", "fused_fma")):
                for s in pair[::-1] if i // 2 % 2 else pair:
                    order += [f"{s}/{m}={STACKS[s][0]}@{m}" for m in (MODES[::-1] if i % 2 else MODES)]
            f = os.path.join(tmp, f"{i}.json")
            reports.append(interleaved(a.build, order, f))
        ms = [{b["name"]: b["samples_ms"] for b in r["backends"]} for r in reports]
        out.update(rounds_per_process=a.rounds, burst=a.burst, stacks={})
        for s in STACKS:
            per = [st.median(x / y for x, y in zip(p[f"{s}/separate"], p[f"{s}/planned"])) for p in ms]
            e = {"speedup_planned_over_separate": round(st.median(per), 4), "ci95_over_processes": boot(per), "per_process": [round(v, 4) for v in per]}
            for m in MODES:
                v = sorted(x for p in ms for x in p[f"{s}/{m}"])
                med = st.median(v)
                e[m] = dict(summary(v, 3), samples=len(v), p95=round(v[-(-95 * len(v) // 100) - 1], 3), throughput_per_s=round(1000 / st.fmean(v), 3))
            out["stacks"][s] = e
            print(f"  {s:12s} separate {e['separate']['median']:8.2f} ms  planned {e['planned']['median']:8.2f} ms  paired {e['speedup_planned_over_separate']:.3f}x {e['ci95_over_processes']}  range {min(per):.3f}..{max(per):.3f}")
        for f in ("im2col", "fused"):  # the Phase 12 ratio, measured again as a by-product
            per = [st.median(x / y for x, y in zip(p[f"{f}_avx2/separate"], p[f"{f}_fma/separate"])) for p in ms]
            out[f"fma_over_avx2_{f}"] = {"speedup": round(st.median(per), 4), "ci95_over_processes": boot(per)}
            print(f"  FMA over AVX2 ({f}, separate buffers): {st.median(per):.3f}x {boot(per)}")
        out["process_reports"] = reports
    elif a.what == "recheck":
        # the three fused stacks behind the main Phase 12 claim; each pair of neighbouring processes runs the reference build and the current build, in alternating order
        configs = ["avx2 3x16=fused:avx2:3,128,512,16", "avx2 6x16=fused:avx2:6,128,512,16", "fma 6x16=fused:avx2fma:6,128,512,16"]
        names = [c.split("=")[0] for c in configs]
        builds = {"reference": a.reference_build, "current": a.build}
        res = {b: [] for b in builds}
        for i in range(a.processes):
            for b in list(builds)[:: -1 if i % 2 else 1]:
                res[b].append(interleaved(builds[b], configs[:1] + (configs[:0:-1] if i // 2 % 2 else configs[1:]), os.path.join(tmp, "r.json")))
        ms = {b: [{x["name"]: x["samples_ms"] for x in r["backends"]} for r in res[b]] for b in builds}
        out.update(rounds_per_process=a.rounds, builds={"reference": "commit 1d0f597 (Phase 12)", "current": "working tree, separate buffers (default)"}, ratios={}, median_ms={})
        for b in builds:
            out["median_ms"][b] = {n: round(st.median(v for p in ms[b] for v in p[n]), 3) for n in names}
            for x, y in ((0, 1), (0, 2), (1, 2)):
                per = [st.median(u / v for u, v in zip(p[names[x]], p[names[y]])) for p in ms[b]]
                out["ratios"][f"{b}: {names[y]} over {names[x]}"] = {"speedup": round(st.median(per), 4), "ci95_over_processes": boot(per), "per_process": [round(v, 4) for v in per]}
                print(f"  {b:9s} {names[y]} over {names[x]}: {st.median(per):.3f}x {boot(per)}  range {min(per):.3f}..{max(per):.3f}")
        for n in names:
            per = [st.median(p[n]) / st.median(q[n]) for p, q in zip(ms["reference"], ms["current"])]
            out["ratios"][f"current over reference: {n}"] = {"speedup": round(st.median(per), 4), "ci95_over_processes": boot(per), "per_process": [round(v, 4) for v in per]}
            print(f"  current over reference, {n}: {st.median(per):.3f}x {boot(per)}")
        print("  median ms", out["median_ms"])
        out["process_reports"] = res
    else:
        if a.affinity:  # inherited by the child processes
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            if not k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t(a.affinity)):
                raise SystemExit("cannot set the affinity mask")
        runs = {(s, m): [] for s in STACKS for m in MODES}
        for i in range(a.processes):
            for s in STACKS:
                for m in MODES[::-1] if i % 2 else MODES:
                    f = os.path.join(tmp, "r.json")
                    runs[s, m].append(execute([f"{a.build}/convrt_benchmark.exe", *STACKS[s][1], "--tile", "6,128,512,16", "--memory", m, "--repetitions", "1", "--warmup", "0", "--iterations", "3",
                                               "--profile-iterations", "0"], f))
        out["stacks"] = {}
        for s in STACKS:
            out["stacks"][s] = {}
            for m in MODES:
                r = runs[s, m]
                g = lambda x, *path: g(x[path[0]], *path[1:]) if path else x
                e = {k: g(r[0], "memory", k) for k in ("intermediate_storage_bytes", "workspace_bytes", "packed_weight_bytes", "executor_owned_bytes", "all_tensor_bytes")}
                e["create_ms"] = summary([g(x, "startup_ms", "executor_create", "median") for x in r])
                e["first_run_ms"] = summary([g(x, "startup_ms", "first_run", "median") for x in r])
                pm = [g(x, "memory", "process_repetition_0") for x in r]
                e["executor_private_bytes_growth"] = summary([p["after_first_run"]["private_bytes"] - p["after_load"]["private_bytes"] for p in pm], 0)
                e["working_set_after_measured_runs"] = summary([p["after_measured_runs"]["working_set_bytes"] for p in pm], 0)
                e["peak_working_set"] = summary([p["after_measured_runs"]["peak_working_set_bytes"] for p in pm], 0)
                out["stacks"][s][m] = e
                print(f"  {s:12s} {m:9s} create {e['create_ms']['median']:7.3f} ms  first {e['first_run_ms']['median']:7.2f} ms  owned {e['executor_owned_bytes']:>9d} B  WS {e['working_set_after_measured_runs']['median'] / 2**20:6.2f} MiB  peak {e['peak_working_set']['median'] / 2**20:6.2f} MiB")
            # paired over the neighbouring processes of one round: planned minus separate, so negative means planned is faster
            series = {m: {"create_ms": [x["startup_ms"]["executor_create"]["median"] for x in runs[s, m]], "first_run_ms": [x["startup_ms"]["first_run"]["median"] for x in runs[s, m]]} for m in MODES}
            for m in MODES:
                series[m]["create_plus_first_ms"] = [c + f for c, f in zip(series[m]["create_ms"], series[m]["first_run_ms"])]
                out["stacks"][s][m]["samples"] = series[m]
            out["stacks"][s]["planned_minus_separate_ms"] = {}
            for k in series["planned"]:
                d = [p - q for p, q in zip(series["planned"][k], series["separate"][k])]
                out["stacks"][s]["planned_minus_separate_ms"][k] = {"median": round(st.median(d), 3), "ci95_over_processes": boot(d)}
                print(f"    planned - separate, {k:21s} {st.median(d):+.3f} ms {boot(d)}")
        out["example_reports"] = {s: {m: runs[s, m][0] for m in MODES} for s in STACKS}
out["machine_before_each_process"] = machine
loads = [m["background_cpu_percent"] for m in machine]
print(f"  background CPU before the {len(loads)} processes: median {st.median(loads)} %, max {max(loads)} %; AC power: {all(m['on_ac_power'] for m in machine)}")
json.dump(out, open(a.output, "w", encoding="utf-8", newline="\n"), indent=1)
