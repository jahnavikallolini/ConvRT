# Final performance summary

A consolidation of the measurements of Phases 5 to 14. Nothing was measured again for this document; every number comes from a report in `benchmarks/results/` and is discussed in the linked phase document.

**How to read it.** All measurements were made on one laptop (Intel i7-1255U: 2 P-cores with SMT, 8 E-cores; Windows 11, MSVC Release), one model, batch 1. Its speed changes with power source, power mode, temperature and the core
Windows picks: the same binary and model took 3.5 s and 9.4 s for the direct convolution in two sessions. Therefore:

* A **speedup** is given only where both sides ran in the same session. Unless noted, they were interleaved and compared pairwise.
* **Milliseconds from different tables must not be divided by each other.**
* "End to end" means one complete inference. "Isolated" means one kernel in a benchmark loop.
* Brackets are 95 % confidence intervals of the median ratio, where they were computed.

## Start and end point

| | Phase 5 baseline | Final optimised configuration |
|---|---|---|
| Convolution / GEMM | direct scalar loops | fused im2col, AVX2 FMA, tile `6,128,512,16` |
| MaxPool / memory / threads | reference / separate / 1 | AVX2 / planned / 10, mixed cores, dynamic schedule |
| Median latency | 3253.6 ms (mean 3283.9, P95 3645.7) | 14.4 ms (mean 14.7, P95 20.4) |
| Throughput | 0.305 inferences/s | 69.4 inferences/s |
| Intermediate tensors | 22,986,656 B | 6,422,528 B |
| Weights + intermediates + workspace | 69,725,536 B | 54,472,768 B |
| Conditions | 30 runs, not pinned, power state not recorded | 8 processes x 10 runs, pinned, mains, "Best performance" |
| Report | `baseline_release.json` | `phase14_best_performance.json` |

**No overall speedup factor is claimed.** The two columns are more than a day apart and in different machine states, and direct and final configuration were never run in one controlled experiment. The difference is clearly more
than two orders of magnitude; an exact factor would suggest a precision these data do not have. The steps in between are controlled:

## The steps

| Step | Compared with | End-to-end speedup | How measured | Source |
|---|---|---|---|---|
| im2col + scalar GEMM | direct convolution | 11.5x and 12.8x (means) | two pairs of consecutive processes, not interleaved | [Phase 6](PHASE6.md) |
| Cache blocking, 3x16 tile | im2col + scalar GEMM | 1.36x, 1.41x | interleaved, two runs, battery | [Phase 7](PHASE7.md) |
| AVX2, 6x16 tile | blocked GEMM, 3x16 | 2.17x, 2.20x | interleaved, two runs, battery | [Phase 8](PHASE8.md) |
| Optimised im2col | AVX2 3x16, reference im2col | 1.08x [1.06, 1.09] | 300 interleaved rounds, battery | [Phase 11](PHASE11.md) |
| Fused im2col | AVX2 3x16, optimised im2col | 1.23x [1.21, 1.24] | same run | [Phase 11](PHASE11.md) |
| FMA | AVX2, same 6x16 tile, fused | 1.44x [1.40, 1.48] P-core, 1.54x [1.49, 1.57] E-core | 12 / 6 processes, pinned, battery | [Phase 12](PHASE12.md) |
| Planned memory | separate buffers, fused FMA | no speedup claimed (1.02x [1.00, 1.02]) | 12 processes, pinned, mains | [Phase 13](PHASE13.md) |
| 10 threads, mixed, dynamic | 1 thread on a P-core, reference MaxPool | 2.51x [2.46, 2.57] | 10 processes, mains, "Best power efficiency" | [Phase 14](PHASE14.md) |
| 10 threads, mixed, dynamic | 1 thread on a P-core, AVX2 MaxPool | 2.72x [2.66, 2.83] | 8 processes, mains, "Best performance" | [Phase 14](PHASE14.md) |

The rows should not be multiplied: they use different baselines and machine states, and gains overlap (a faster convolution makes everything else a larger share). In Phase 6 a later session on a slower machine state gave 21x to 24x for the
first step, which shows how far such a ratio can move. About 2.0x to 2.6x of it comes from the compiler's automatic SSE2 vectorisation, not from hand-written code.

## Convolution backends

| Backend | Compared with | Speedup | Extra workspace |
|---|---|---|---|
| Direct | - | reference | none |
| im2col, scalar GEMM | direct | 11.5x to 12.8x | 7,375,872 B |
| Fused, portable blocked GEMM | im2col (optimised), same GEMM | 1.10x [1.09, 1.11] | 131,072 B |
| Fused, AVX2 | im2col (reference), same GEMM | 1.32x [1.30, 1.34] | 131,072 B |

Fused was never measured against direct in the same session. With threads, fused also scales better, because its panels are built in parallel (2.65x against 2.00x for im2col with FMA, 1 to 10 threads).

## GEMM kernels

| Kernel | Isolated, all 20 convolutions | End to end |
|---|---|---|
| Blocked 3x16, compiler-vectorised | 214.5 ms (1.00x) | 1.00x |
| AVX2 3x16 | 97.7 ms (2.19x) | 1.96x, 1.89x |
| AVX2 6x16 | 86.0 ms (2.49x) | 2.17x, 2.20x |

These are one session ([Phase 8](PHASE8.md), im2col path). FMA was measured later: over AVX2 with the same tile, the GEMM share of the convolutions became 1.64x faster on a P-core (159.1 to 97.0 ms, profiled) and the whole network 1.44x.
A recheck without background load gave 1.47x to 1.50x. FMA rounds once per step instead of twice, so its results differ in the last bits (at most 8.1e-6 in the logits); all other kernels are bit-identical to the direct convolution.

## Memory

| Bytes owned by model and executor | Weights | Intermediates | Workspace | Total |
|---|---|---|---|---|
| Direct, separate (Phase 5) | 46,738,880 | 22,986,656 | 0 | 69,725,536 |
| im2col, separate | 46,738,880 | 22,986,656 | 7,375,872 | 77,101,408 |
| Fused, separate | 46,738,880 | 22,986,656 | 131,072 | 69,856,608 |
| Fused, planned, 1 thread | 46,738,880 | 6,422,528 | 131,072 | 53,292,480 |
| Fused, planned, 10 threads | 46,738,880 | 6,422,528 | 1,311,360 | 54,472,768 |

```mermaid
xychart-beta
    title "Intermediates + workspace (MiB)"
    x-axis ["direct", "im2col", "fused", "fused planned", "planned, 10 threads"]
    y-axis "MiB" 0 --> 32
    bar [21.92, 28.96, 22.05, 6.25, 7.38]
```

Planning reduces the intermediate tensors by **72.1 %** and creating the executor by about 4 ms. The arena equals the lower bound given by the live tensors for this model; the planner is a heuristic and does not guarantee that in general.
The **peak** working set of the process does not change (94.7 MiB), because it is reached while the model is loading. After an inference the working set is 56.5 instead of 72.3 MiB.

## Threads

Fused FMA, each column relative to one P-core thread of its own run. Two threads use the static schedule on P-cores, the others the dynamic schedule on mixed cores.

| Threads | "Best power efficiency", reference MaxPool: ms, speedup | "Best performance", AVX2 MaxPool: ms, speedup | Efficiency (second run) |
|---|---|---|---|
| 1 | 46.9, 1.00 | 40.3, 1.00 | 1.00 |
| 2 | 27.2, 1.72 [1.63, 1.75] | 22.9, 1.77 [1.71, 1.78] | 0.88 |
| 4 | 25.1, 1.84 [1.77, 1.88] | 20.4, 1.96 [1.85, 2.02] | 0.49 |
| 8 | 20.5, 2.32 [2.25, 2.34] | 15.4, 2.54 [2.49, 2.73] | 0.32 |
| 10 | 18.3, 2.51 [2.46, 2.57] | 14.4, 2.72 [2.66, 2.83] | 0.27 |
| 12 | 17.8, 2.52 [2.47, 2.64] | 14.4, 2.74 [2.67, 2.87] | 0.23 |

```mermaid
xychart-beta
    title "Speedup over one P-core thread, Best performance run"
    x-axis "Threads" ["1", "2", "4", "8", "10", "12"]
    y-axis "Speedup" 0 --> 3
    bar [1.00, 1.77, 1.96, 2.54, 2.72, 2.74]
```

The two runs differ in MaxPool kernel as well as power mode. The convolutions alone scale the same in both (3.17x and 3.20x at 10 threads), so the power mode is not shown to change the scaling, and nothing is claimed about absolute speed.
More than 10 threads bring no useful gain. What limits scaling is discussed in [Phase 14](PHASE14.md): the operators that stay on one thread, and cores that deliver less together than separately. Why they do was not isolated.

## P-cores, E-cores, mixed

Speedup over one P-core thread, "Best power efficiency", dynamic schedule:

| Threads | P-cores | E-cores | Mixed |
|---|---|---|---|
| 1 | 1.00 | 0.41 [0.40, 0.46] | 1.00 |
| 2 | 1.60 [1.55, 1.69] | 0.70 [0.68, 0.73] | 1.61 [1.56, 1.65] |
| 4 | 1.78 [1.62, 1.93] (SMT) | 1.09 [1.01, 1.12] | 1.84 [1.77, 1.88] |
| 8 | - | 1.53 [1.41, 1.65] | 2.32 [2.25, 2.34] |

The mixed column is a separate experiment with the same baseline configuration. With **static** scheduling on mixed cores, 4 threads are slower than 2 (1.27x against 1.72x), because P-cores wait for E-cores.

## An operator speedup is not a network speedup

| Change | Isolated or per operator | End to end |
|---|---|---|
| AVX2 GEMM 6x16 | 2.49x | 2.17x to 2.20x |
| MaxPool, portable kernel | 6.75x isolated, 6.4x in the network | 1.03x [1.02, 1.04] |
| AVX2 MaxPool with the FMA stack, 1 thread | - | 1.06x [1.05, 1.08] |
| AVX2 MaxPool with the FMA stack, 10 threads | - | 17.7 to 15.4 ms (2.29x and 2.64x over the same baseline) |

MaxPool shows how the balance shifts. It was not worth SIMD in Phase 10, when it was under 3 % of an inference; with ten threads on the convolutions it is worth having, because it stays on one thread.

## What did not help

* Other GEMM loop orders: 0.24x to 0.69x of the original order.
* Packing the weights: no measurable gain with FMA (1.01x [0.99, 1.04]), for 43 MiB of extra memory.
* An 8x16 register tile: spills registers, 0.98x end to end.
* Static or round-robin scheduling on mixed cores; 12 threads instead of 10; tuning the spin time of idle workers.

## Caveats

* Phases 7, 8, 9, 11 and 12 ran on battery; the Phase 6 and 10 reports do not record the power source. During Phases 8 to 12 a forgotten background process used about half a core for part of the time. The main Phase 12 ratios were repeated without it and confirmed ([Phase 13](PHASE13.md)); Phases 8 to 11 were not repeated.
* Phases 5 to 11 were not pinned. Phase 12 found that their "slow state" is Windows placing the process on an E-core.
* Before Phase 12, intervals were computed over rounds of a single process and are too narrow: differences of a few percent (Phases 9 to 11) are less certain than they look.
* No hardware counters, clock frequencies or energy were recorded.

## Reproducing

    python benchmarks/phase14_threads.py bestperf --processes 8 --output out.json     # final configuration; needs mains power and the mode "Best performance"
    python benchmarks/phase14_threads.py scaling --processes 10 --output out.json
    python benchmarks/phase12_replicate.py --processes 12 --rounds 10 --affinity 4 --output out.json --config "avx2=fused:avx2:6,128,512,16" --config "fma=fused:avx2fma:6,128,512,16"
    python benchmarks/phase13_memory.py steady --affinity 4 --burst 1 --processes 12 --rounds 8 --output out.json

Write to a new file: the reports in `benchmarks/results/` are the historical record.
