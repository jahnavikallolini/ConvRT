"""Compare two ConvRT benchmark JSON reports (baseline first, candidate second) as a markdown table.

    python benchmarks/compare_reports.py benchmarks/results/phase6_direct.json benchmarks/results/phase6_im2col.json

Speedup = baseline / candidate for times (above 1 means the candidate is faster) and candidate / baseline for throughput.
"""
import json
import sys


def conv_total_ms(report):
    prof = report.get("profiling", {})
    for op in prof.get("per_operator", []):
        if op["op"] == "Conv":
            return op["total_ns"] / 1e6
    return None


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    a, b = (json.load(open(p, encoding="utf-8")) for p in argv[1:])
    sa, sb = a["steady_state"]["latency_ms_pooled"], b["steady_state"]["latency_ms_pooled"]
    rows = [
        ("Mean inference latency (ms)", sa["mean"], sb["mean"], "time"),
        ("Median latency (ms)", sa["median"], sb["median"], "time"),
        ("Minimum latency (ms)", sa["min"], sb["min"], "time"),
        ("P95 latency (ms)", sa["p95"], sb["p95"], "time"),
        ("Std deviation (ms)", sa["stddev"], sb["stddev"], "none"),
        ("Throughput (inferences/s)", a["steady_state"]["throughput_inferences_per_second"], b["steady_state"]["throughput_inferences_per_second"], "rate"),
        ("Total Conv time, profiled (ms)", conv_total_ms(a), conv_total_ms(b), "time"),
        ("Workspace bytes", a["memory"].get("workspace_bytes", 0), b["memory"].get("workspace_bytes", 0), "none"),
        ("First run, mean (ms)", a["startup_ms"]["first_run"]["mean"], b["startup_ms"]["first_run"]["mean"], "time"),
    ]
    print(f"| Metric | {a['configuration'].get('conv_backend', 'direct')} | {b['configuration'].get('conv_backend', 'direct')} | Change |")
    print("|---|---:|---:|---:|")
    for name, x, y, kind in rows:
        if x is None or y is None:
            continue
        if kind == "time" and y:
            change = f"{x / y:.2f}x speedup"
        elif kind == "rate" and x:
            change = f"{y / x:.2f}x"
        else:
            change = ""
        fx = f"{x:,.3f}" if isinstance(x, float) else f"{x:,}"
        fy = f"{y:,.3f}" if isinstance(y, float) else f"{y:,}"
        print(f"| {name} | {fx} | {fy} | {change} |")
    print()
    print("output checksum:", a["output"]["checksum_fnv1a64"], "vs", b["output"]["checksum_fnv1a64"], "(identical)" if a["output"]["checksum_fnv1a64"] == b["output"]["checksum_fnv1a64"] else "(DIFFERENT)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
