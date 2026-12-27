"""Phase 14 measurements: thread pool, multithreaded GEMM, network scaling, schedules, affinities, independent streams.

  python benchmarks/phase14_threads.py EXPERIMENT --output benchmarks/results/phase14_X.json [--processes N] [--rounds N]

Every experiment starts several convrt_parallel_bench processes; inside a process all configurations are interleaved. A process is one sample: ratios are
taken per process between medians of the same process, and the 95 % confidence intervals are bootstrapped over processes. The configurations are given in a
different order to each process. Before each process the script records mains power and the background CPU load, and it refuses to start on battery.
Thread counts and affinities the detected topology cannot provide are left out.
"""
import argparse
import ctypes
import json
import os
import random
import re
import statistics as st
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes

BUILD = "build/release"
EXPERIMENTS = ("pool", "gemm", "scaling", "schedules", "affinity", "stacks", "streams", "spin", "serial", "compute", "singlethread", "bestperf")
ap = argparse.ArgumentParser()
ap.add_argument("what", choices=EXPERIMENTS)
ap.add_argument("--output", required=True)
ap.add_argument("--processes", type=int, default=6)
ap.add_argument("--reference-build", help="singlethread: build directory of the previous commit")
ap.add_argument("--rounds", type=int, default=0)
ap.add_argument("--allow-battery", action="store_true", help="for trying the script out; the report is marked")
a = ap.parse_args()
rng = random.Random(14)


def busy_percent(seconds=0.5):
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


def boot(values):
    b = sorted(st.median(rng.choices(values, k=len(values))) for _ in range(4000))
    return [round(b[100], 4), round(b[3899], 4)]


def power_mode():
    import winreg
    names = {"961cc777-2547-4f9d-8174-7d86181b8a7a": "best power efficiency", "00000000-0000-0000-0000-000000000000": "balanced", "ded574b5-45a0-4f42-8737-46345c09c238": "best performance"}
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes") as k:
        guid = winreg.QueryValueEx(k, "ActiveOverlayAcPowerScheme")[0]
    return names.get(guid, guid)


topology = subprocess.run([os.path.abspath(f"{BUILD}/convrt_env_probe.exe"), "--topology"], capture_output=True, text=True, check=True).stdout
classes = [int(m) for m in re.findall(r"class \d+: \d+ cores, (\d+) logical", topology)]  # fastest class first
LOGICAL = sum(classes)
LIMIT = {"default": LOGICAL, "mixed": LOGICAL if len(classes) > 1 else 0, "pcores": classes[0] if len(classes) > 1 else 0, "ecores": sum(classes[1:])}
COUNTS = (1, 2, 4, 6, 8, 10, 12)
FMA = "fused_avx2fma"


def cfg(stack, threads, affinity, schedule="static", *rest):
    return "_".join(map(str, (stack, threads, affinity, schedule) + rest)) + "=" + ":".join(map(str, (stack, threads, affinity, schedule) + rest))


def sweep(stack, affinities, schedules=("static",), counts=COUNTS):
    return [cfg(stack, n, f, s) for f in affinities for n in counts if n <= LIMIT[f] for s in (schedules if n > 1 else ("static",))]


base = cfg(FMA, 1, "pcores") if len(classes) > 1 else cfg(FMA, 1, "default")
mode, rounds, configs = "network", 8, []
if a.what == "pool":
    mode, rounds = "pool", 10
elif a.what == "gemm":
    mode, rounds = "gemm", 6
    for s in ("im2col_avx2", "im2col_avx2fma", "im2col_avx2packedfma"):
        configs += [cfg(s, n, f, d) for f, n, d in (("pcores", 1, "static"), ("ecores", 1, "static"), ("pcores", 2, "static"), ("mixed", 4, "static"), ("ecores", 8, "static"), ("mixed", 10, "static"), ("mixed", 10, "dynamic"))]
    base = cfg("im2col_avx2fma", 1, "pcores")
elif a.what == "scaling":
    configs = sweep(FMA, ("mixed",), ("static", "dynamic"))
elif a.what == "affinity":
    configs = [base] + sweep(FMA, ("default", "pcores", "ecores"), ("dynamic",))
elif a.what == "schedules":
    configs = [base] + [cfg(FMA, n, "mixed", s) for n in (2, 4, 10) for s in ("static", "roundrobin", "dynamic")] + [cfg(FMA, n, "ecores", s) for n in (4, 8) for s in ("static", "roundrobin", "dynamic")]
elif a.what == "stacks":
    for s in ("im2col_avx2", "im2col_avx2fma", "fused_avx2", FMA, "fused_avx2packedfma"):
        configs += [cfg(s, 1, "pcores"), cfg(s, 10, "mixed", "dynamic")]
    configs += [cfg(FMA, 1, "pcores", "static", "planned"), cfg(FMA, 10, "mixed", "dynamic", "planned")]
elif a.what == "streams":
    mode, rounds = "streams", 1
    configs = [cfg(FMA, n, "mixed") for n in (1, 2, 4, 6, 8, 10, 12) if n <= LOGICAL]
    base = configs[0]
elif a.what == "spin":
    configs = [cfg(FMA, 10, "mixed", "dynamic", "separate", us) for us in (0, 20, 100, 1000)]
    base = configs[2]
elif a.what == "serial":  # the largest operator that stays on one thread: MaxPool with the reference and with the Phase 10 AVX2 kernel
    configs = [cfg(FMA, n, f, s, "separate", 100, k) for n, f, s in ((1, "pcores", "static"), (10, "mixed", "dynamic")) for k in ("reference", "avx2")]
    base = configs[0]
elif a.what == "bestperf":  # supplement: the recommended configuration in the Windows power mode "Best performance"
    rounds = 10
    configs = [cfg(FMA, n, f, s, "planned", 100, "avx2") for n, f, s in ((1, "pcores", "static"), (2, "pcores", "static"), (4, "mixed", "dynamic"), (8, "mixed", "dynamic"), (10, "mixed", "dynamic"), (12, "mixed", "dynamic"))]
    base = configs[0]
elif a.what == "compute":
    mode, rounds = "compute", 1
    configs = [cfg(FMA, n, "mixed") for n in (1, 2, 4, 6, 8, 10, 12) if n <= LOGICAL] + [cfg(FMA, n, "ecores") for n in (1, 8) if n <= LIMIT["ecores"]]
    base = configs[0]
if mode != "pool" and base not in configs:
    configs.insert(0, base)
configs = list(dict.fromkeys(configs))
rounds = a.rounds or rounds

if a.what == "singlethread":  # one-thread latency of this build against the previous commit: neighbouring processes run the two builds, in alternating order
    fastest = re.search(rf"^ +0 +(\d+) +\d+ +0 +{re.search(r'class (\d+):', topology)[1]} .*yes$", topology, re.M)
    mask = 1 << int(fastest[1])
    stacks = ["im2col avx2=im2col:avx2:3,128,512,16", "im2col fma=im2col:avx2fma:6,128,512,16", "im2col packedfma=im2col:avx2packedfma:6,128,512,16", "fused avx2=fused:avx2:3,128,512,16", "fused fma=fused:avx2fma:6,128,512,16"]
    res, machine = {"reference": [], "current": []}, []
    for p in range(a.processes):
        for b in list(res)[::-1 if p % 2 else 1]:
            state = {"on_ac_power": on_ac(), "background_cpu_percent": busy_percent()}
            if not state["on_ac_power"] and not a.allow_battery:
                sys.exit("on battery power: not measuring")
            with tempfile.TemporaryDirectory() as tmp:
                out = os.path.join(tmp, "r.json")
                exe = os.path.abspath(os.path.join(a.reference_build if b == "reference" else BUILD, "convrt_interleaved_bench.exe"))
                subprocess.run([exe, "--rounds", str(a.rounds or 8), "--warmup", "1", "--burst", "1", "--affinity", str(mask), "--output", out] + [x for s in stacks for x in ("--config", s)], check=True, stdout=subprocess.DEVNULL)
                res[b].append({x["name"]: st.median(x["samples_ms"]) for x in json.load(open(out, encoding="utf-8"))["backends"]})
            machine.append(state)
    doc = {"schema": "convrt-phase14-singlethread-1", "affinity_mask": mask, "processes_per_build": a.processes, "windows_power_mode_on_ac": power_mode(), "machine_state_before_each_process": machine,
           "method": "ratio = current build / previous commit, medians of neighbouring processes; bootstrap 95% CI over the pairs", "stacks": {}}
    for s in res["current"][0]:
        ratio = [c[s] / r[s] for c, r in zip(res["current"], res["reference"])]
        doc["stacks"][s] = {"previous_commit_ms": round(st.median(r[s] for r in res["reference"]), 3), "current_ms": round(st.median(r[s] for r in res["current"]), 3), "ratio": round(st.median(ratio), 4), "ci95": boot(ratio)}
        print(s, doc["stacks"][s])
    with open(a.output, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    sys.exit(0)

machine, reports = [], []
with tempfile.TemporaryDirectory() as tmp:
    out = os.path.join(tmp, "r.json")
    for p in range(a.processes):
        state = {"on_ac_power": on_ac(), "background_cpu_percent": busy_percent()}
        if not state["on_ac_power"] and not a.allow_battery:
            sys.exit("on battery power: not measuring")
        if a.what == "bestperf":
            state["windows_power_mode"] = power_mode()
            if state["windows_power_mode"] != "best performance":
                sys.exit("the Windows power mode is not Best performance: not measuring")
        order = rng.sample(configs, len(configs))
        cmd = [os.path.abspath(f"{BUILD}/convrt_parallel_bench.exe"), mode, "--output", out, "--rounds", str(rounds)] + [x for c in order for x in ("--config", c)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        state["on_ac_power_after"] = on_ac()
        if not state["on_ac_power_after"] and not a.allow_battery:
            sys.exit("the power supply was disconnected during a process: nothing written")
        machine.append(state)
        reports.append(json.load(open(out, encoding="utf-8")))


def r4(x):
    return round(x, 4)


def summary(values):
    return {"median": r4(st.median(values)), "mean": r4(st.fmean(values)), "min": r4(min(values)), "max": r4(max(values)), "ci95_of_median": boot(values)}


result = {"schema": "convrt-phase14-threads-1", "experiment": a.what, "processes": a.processes, "rounds_per_process": rounds, "cpu": reports[0]["cpu"], "topology": topology, "windows_power_mode_on_ac": power_mode(),
          "method": "configurations interleaved in every process; value of a process = median of its rounds; statistics and bootstrap 95% CI over processes; ratios paired within a process",
          "machine_state_before_each_process": machine}
if mode == "pool":
    result["pools"] = []
    for i, row in enumerate(reports[0]["pools"]):
        result["pools"].append({"workers": row["workers"], **{k: summary([st.median(r["pools"][i][k]) for r in reports]) for k in ("create_us", "destroy_us", "job_hot_us", "job_cold_us")}})
else:
    key = {"gemm": "network_samples_ms", "network": "samples_ms", "streams": "inferences_per_second", "compute": "giga_macs_per_second"}[mode]
    by = [{c["name"]: c for c in r["configs"]} for r in reports]
    base_name = base.split("=")[0]
    result["baseline"] = base_name
    if mode == "gemm":
        result["shapes"] = reports[0]["shapes"]
    if mode == "network":
        result["nodes"] = reports[0]["nodes"]
    result["configs"] = []
    for c in configs:
        name = c.split("=")[0]
        rows = [b[name] for b in by]
        value = [st.median(r[key]) for r in rows]
        own_base = base_name
        if a.what in ("gemm", "stacks"):  # speedup against the same backend on one P-core
            own_base = f"{rows[0]['stack']}_1_pcores_static" + ("_planned" if rows[0]["memory"] == "planned" else "")
        b = [st.median(x[own_base][key]) for x in by]
        ratio = [v / w if mode in ("streams", "compute") else w / v for v, w in zip(value, b)]
        n = rows[0]["threads"]
        e = {k: rows[0][k] for k in ("name", "stack", "threads", "affinity", "schedule", "memory", "spin_us", "maxpool") if k in rows[0]}
        e.update({"unit": key if mode in ("streams", "compute") else "ms", "value": summary(value), "per_process": [r4(v) for v in value], "speedup_baseline": own_base,
                  "speedup": {"median": r4(st.median(ratio)), "ci95": boot(ratio)}, "efficiency": r4(st.median(ratio) / n)})
        if mode == "network":
            pooled = sorted(x for r in rows for x in r[key])
            e["p95_ms_of_all_rounds"] = r4(pooled[-(-len(pooled) * 95 // 100) - 1]) if len(pooled) >= 20 else None
            e["throughput_inferences_per_second"] = r4(1e3 / st.median(value))
            e["checksum"] = rows[0]["checksum"]
            for k in ("create_ms", "first_run_ms"):
                e[k] = summary([r[k] for r in rows])
            for k in ("workspace_bytes", "intermediate_storage_bytes", "packed_weight_bytes"):
                e[k] = rows[0][k]
            e["profile"] = {k: [r4(st.median(r[k][i] for r in rows)) for i in range(len(rows[0][k]))] for k in ("node_median_ms", "worker_busy_median_ms", "worker_barrier_median_ms", "worker_wake_median_ms")}
            e["profile"]["total_ms"] = r4(st.median(st.median(r["profiled_ms"]) for r in rows))
            if rows[0]["parallel_region_ms"]:
                e["profile"]["parallel_region_ms"] = r4(st.median(st.median(r["parallel_region_ms"]) for r in rows))
                e["profile"]["pool_jobs"] = rows[0]["pool_jobs"][0]
        if mode == "gemm":
            e["shape_median_ms"] = [r4(st.median(r["shape_median_ms"][i] for r in rows)) for i in range(len(rows[0]["shape_median_ms"]))]
        if mode == "streams":
            e["mean_stream_latency_ms"] = summary([st.median(r["mean_stream_latency_ms"]) for r in rows])
        result["configs"].append(e)
        print(f"{name:48s} {e['value']['median']:9.2f} {e['unit'][:3]}  speedup {e['speedup']['median']:6.3f} {e['speedup']['ci95']}  eff {e['efficiency']:.2f}")
if not all(m["on_ac_power"] and m["on_ac_power_after"] for m in machine):
    result["warning"] = "measured on battery power: trial run, not a result"
with open(a.output, "w", encoding="utf-8", newline="\n") as f:
    json.dump(result, f, indent=1)
    f.write("\n")
print("background CPU %:", [m["background_cpu_percent"] for m in machine])
