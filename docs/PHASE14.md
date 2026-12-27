# Phase 14: multithreading and hybrid CPU scheduling

Goal: use several cores for one inference, without changing any result or default, and find out what helps on a CPU with two kinds of cores.

Result (i7-1255U: 2 P-cores with SMT, 8 E-cores; fused convolution with the FMA GEMM):

* One inference takes **18.3 ms with 10 threads instead of 46.9 ms** with one thread on a P-core: paired speedup **2.51x**, 95 % CI [2.46, 2.57]. Latency and throughput of a single
  stream of inferences both improve. Parallel efficiency is low (0.25). With the existing AVX2 MaxPool kernel in addition, 10 threads take 15.4 ms.
* Two threads on the two P-cores give 1.72x at an efficiency of 0.86; everything beyond that costs much more CPU time per inference.
* Static work distribution fails on mixed cores: 4 threads are *slower* than 2. The dynamic schedule fixes most of that and is the only one worth using across core types.
* Results are bit-identical to one thread for each of the 13 convolution/GEMM combinations that can use threads.

One thread remains the default. Nothing chooses a thread count, affinity or schedule automatically.

## Usage

```cpp
ExecutorOptions o;
o.conv = ConvBackend::FusedIm2ColGemm;
o.gemm = GemmBackend::Avx2Fma;
o.tiles.bm = 6;
o.threads = 10;                                              // default 1; includes the thread that calls run()
o.affinity.strategy = platform::CoreAffinity::Mixed;         // Default, Performance, Efficiency, Mixed, Explicit (group + mask)
o.schedule = Schedule::Dynamic;                              // default Contiguous
```

    build\release\convrt_env_probe.exe --topology
    build\release\convrt_benchmark.exe --conv fused --gemm avx2fma --tile 6,128,512,16 --threads 10 --affinity mixed --schedule dynamic

`--affinity` is `default`, `pcores`, `ecores`, `mixed` or `mask:N`; `--schedule` is `static`, `roundrobin` or `dynamic`. A request the machine cannot satisfy makes `create()` fail with
`InvalidParameter` or `Unsupported` and a reason; there is **no silent fallback** to another configuration. A CPU without AVX2 or FMA behaves as in Phase 12.

## Thread pool (`runtime/thread_pool.h`)

**Ownership.** The executor owns its pool. The alternative, an execution context shared by several executors, was rejected: an executor is already a single-threaded object with
exclusive buffers, so owning the pool gives the same lifetime rules, needs no new object in the API, and there is no global state. The price is one set of (sleeping) threads per
multithreaded executor.

**Lifecycle.** `create()` starts N-1 threads and returns when all have reported in and, if requested, verified their affinity. The calling thread is worker 0. The destructor joins the
threads. If a thread cannot be started or pinned, those already running are joined and an error is returned. The pool cannot move (threads hold its address); it sits behind a `unique_ptr`, so
moving the executor moves the pointer only. `Executor::create()` starts the pool last, so a rejected configuration starts no thread.

**Dispatch.** `run(function pointer, context)` calls the function once per worker and returns when all are done. No thread is created and nothing is allocated. Workers watch a generation
counter: they spin for up to 100 us, then sleep on a condition variable. Registering as a sleeper and looking at the counter, against advancing the counter and looking for sleepers, are both
sequentially consistent, so a wake-up cannot be lost. The caller waits for the workers in the same way.

**Concurrency model.** One job at a time and one parallel layer. A nested or concurrent `run()` is refused with an error and executes nothing. More workers than tiles or than processors
is allowed; waiting inside a job yields the processor. Workers adopt the caller's SSE control word (rounding, FTZ, DAZ), since new threads would otherwise compute with the default mode.

## Topology and affinity (`platform/cpu_topology.h`)

`GetLogicalProcessorInformationEx` reports cores, SMT siblings, efficiency classes, processor groups and NUMA nodes; the process affinity mask is respected. Nothing is inferred from processor
numbers. Performance cores are those of the highest efficiency class. With only one class reported, `pcores`, `ecores` and `mixed` are refused as unsupported instead of guessed, because Windows
does not say whether the cores are equal or the information is missing.

Worker i is pinned to the i-th selected processor: one per physical core first, faster classes first, SMT siblings last. Each pin is read back. The calling thread is not ours, so `Executor::run()`
pins it only for the duration of the run and restores its affinity on every return path.

## Parallel GEMM

Every output element is computed by exactly one worker, by the unchanged kernels, in the same order over k, with the bias last. There are no reductions across threads, so results cannot depend
on the thread count or schedule, for FMA as well.

**im2col path** (`gemm_parallel.cpp`): the output channels are cut into groups of `bm` rows; each worker runs the existing single-threaded GEMM on its rows. Inputs are shared read-only, output rows
are disjoint, no synchronisation until the end. The im2col matrix itself is still built by the calling thread.

**Fused path** (`conv_fused.cpp`), one of two partitionings per convolution:

| | by position | shared panel |
|---|---|---|
| unit | runs of 16 output positions, all channels | groups of `bm` output channels |
| im2col panel | private per worker | one, built together (disjoint rows) |
| synchronisation | none | barrier after building and after using each panel |
| used when | an even split keeps the average worker at least 80 % as busy as the most loaded one | otherwise (layer 4 always with threads; layer 3 with 4, 6, 8, 10 or 12) |

No panel is generated more than once. Partitioning by channel alone would have needed either duplicate generation or a barrier per panel everywhere; partitioning by position alone cannot share
out the 49 positions of layer 4. Convolutions below 2^20 multiply-adds stay on the calling thread; all of ResNet-18's are larger.

**Schedules.** `Contiguous`: equal ranges. `RoundRobin`: small chunks in turn. `Dynamic`: small chunks claimed from an atomic counter; which worker computes a chunk varies, the result does not.
Dynamic was added because static distribution proved insufficient on mixed cores (below).

ReLU, Add, MaxPool, the final Gemm and ReduceMean, and im2col on the non-fused path run on the calling thread.

## Correctness and safety

* Kernel level: 23,478 multithreaded products (7 GEMM backends, 1 to 12 workers, 3 schedules; tails in M, N and K, fewer groups than workers, unaligned pointers, guard regions) and 1,560
  convolutions (batch 2, odd sizes, both partitionings, workspace guards) bit-identical to the single-threaded call of the same backend.
* Network: 13 combinations x separate and planned memory x 2, 4 and 12 threads x 13 inputs (seeds 0-2, 10 real images): 49/49 node outputs and the logits bit-identical to one thread, the usual
  tolerance against PyTorch, same top-1. With the planned arena, a check after every node that nothing outside its own output changed. Round-robin, dynamic and pinned (P, E, mixed) runs: 91
  configurations on seed 0. Debug builds run the scalar GEMMs on 2 of the 13 inputs.
* Pool: 1 to 16 workers, empty jobs, repeated creation, destruction while spinning and asleep, refused threads and pins, nested and concurrent use, moves, exact thread counts.
* No allocation and no new thread in `run()`, including the first one, for all 13 combinations. The test found one real case: the first use of an FMA backend in a process did its CPU detection
  inside `run()`, which allocates in Debug builds. `create()` does it now.
* AddressSanitizer: clean. MSVC has no ThreadSanitizer, so data races are covered only by the design argument, by bit-exact results, and by a one-minute stress run (364,697 jobs timed around the
  moment workers fall asleep: no wrong result, no lost wake-up). That is evidence, not proof.
* Final code: CTest 29/29 in Release and in Debug, Python suite 86/86, `.cvrt` file valid. The AddressSanitizer build covered the pool, GEMM, fused convolution and network tests except the scalar
  network part. The sanitizer build script and the stress program are not part of the repository.

## Measurement method

`benchmarks/phase14_threads.py` drives `convrt_parallel_bench`. All configurations of an experiment are interleaved in every process; each timed run follows an untimed one of the same executor; 6 to 12
processes per experiment; speedups are paired within a process; 95 % intervals are bootstrapped over processes. Release build, mains power (checked before and after each process), no other
benchmark or test running. Background CPU load was recorded before each process: mostly below 10 %, but 14 to 35 % before six processes (two each of pool and streams, one each of stacks and
compute). Raw per-process values and the machine state are in `benchmarks/results/phase14_*.json`.

Two conditions matter when reading the numbers:

* Windows was in the power mode **"Best power efficiency"**, except in the supplementary run described under "Power mode".
* The laptop slowed down as it warmed up: the one-thread baseline was 47 ms in the first experiments, 52 ms later, and 40 ms after a pause. **Compare speedups, not milliseconds, between tables.**

Trial runs made earlier on battery power (one P-core at about 150 ms) were discarded and are not in any report.

## Scaling

Fused FMA, `mixed` (P-cores first, then E-cores, SMT siblings last), baseline one thread on a P-core (`phase14_scaling.json`, 10 processes). Efficiency is speedup / threads.

| Threads | schedule | median ms | mean | P95 | inferences/s | speedup [95 % CI] | efficiency |
|---|---|---|---|---|---|---|---|
| 1 | - | 46.9 | 46.0 | 51.5 | 21.3 | 1.00 | 1.00 |
| 2 | static | 27.2 | 27.2 | 32.0 | 36.7 | 1.72 [1.63, 1.75] | 0.86 |
| 2 | dynamic | 29.4 | 28.7 | 32.0 | 34.0 | 1.61 [1.56, 1.65] | 0.81 |
| 4 | static | 37.0 | 36.0 | 43.2 | 27.0 | 1.27 [1.26, 1.30] | 0.32 |
| 4 | dynamic | 25.1 | 25.3 | 30.3 | 39.9 | 1.84 [1.77, 1.88] | 0.46 |
| 6 | static | 33.1 | 32.1 | 38.1 | 30.2 | 1.42 [1.38, 1.50] | 0.24 |
| 6 | dynamic | 22.2 | 22.2 | 25.7 | 45.0 | 2.08 [2.03, 2.13] | 0.35 |
| 8 | static | 26.2 | 26.5 | 36.2 | 38.1 | 1.77 [1.64, 1.84] | 0.22 |
| 8 | dynamic | 20.5 | 20.2 | 27.4 | 48.8 | 2.32 [2.25, 2.34] | 0.29 |
| 10 | static | 23.5 | 25.0 | 48.7 | 42.6 | 1.98 [1.78, 2.03] | 0.20 |
| 10 | dynamic | 18.3 | 18.2 | 21.5 | 54.5 | 2.51 [2.46, 2.57] | 0.25 |
| 12 | static | 20.6 | 20.2 | 40.7 | 48.6 | 2.29 [2.23, 2.34] | 0.19 |
| 12 | dynamic | 17.8 | 17.9 | 23.5 | 56.2 | 2.52 [2.47, 2.64] | 0.21 |

12 threads are not distinguishable from 10: the last two are SMT siblings of the P-cores.

**Schedules** (`phase14_schedules.json`): with 10 mixed threads static gives 1.79x, round-robin 1.84x, dynamic 2.45x. On equal cores the schedule makes no measurable difference (8 E-cores: 1.50, 1.49,
1.53), and with two P-cores static is slightly ahead of dynamic (1.68 against 1.56).

**Core types** (`phase14_affinity.json`, dynamic):

| Threads | P-cores | E-cores | mixed (scaling run) | not pinned |
|---|---|---|---|---|
| 1 | 1.00 | 0.41 [0.40, 0.46] | 1.00 | 1.06 [1.00, 1.11] |
| 2 | 1.60 [1.55, 1.69] | 0.71 [0.68, 0.73] | 1.61 | 1.60 [1.49, 1.72] |
| 4 | 1.78 [1.62, 1.93] (SMT) | 1.09 [1.01, 1.12] | 1.84 | 1.85 [1.74, 1.90] |
| 8 | - | 1.53 [1.41, 1.65] | 2.32 | 2.19 [2.05, 2.29] |
| 10 | - | - | 2.51 | 2.32 [2.17, 2.41] |
| 12 | - | - | 2.52 | 2.33 [2.04, 2.45] |

An E-core is 0.41 of a P-core here; four of them roughly equal one P-core. SMT adds little (1.60 to 1.78, overlapping intervals). Leaving placement to Windows costs little when the schedule is dynamic,
as far as separate experiments can tell; pinning mainly makes the outcome predictable.

**Backends** (`phase14_stacks.json`, 10 mixed threads, dynamic, each against itself on one P-core):

| | 1 thread ms | 10 threads ms | speedup |
|---|---|---|---|
| im2col, AVX2 | 86.3 | 35.4 | 2.45 [2.29, 2.53] |
| im2col, AVX2 FMA | 55.1 | 27.9 | 2.00 [1.88, 2.13] |
| fused, AVX2 | 75.9 | 27.5 | 2.75 [2.69, 2.85] |
| fused, AVX2 FMA | 52.7 | 20.2 | 2.65 [2.47, 2.78] |
| fused, AVX2 FMA, packed weights | 52.3 | 19.6 | 2.62 [2.46, 2.74] |
| fused, AVX2 FMA, planned memory | 52.7 | 20.3 | 2.58 [2.50, 2.67] |

The fused path scales better than im2col because its panels are built in parallel. Packing and the memory strategy make no measurable difference to scaling.

**Isolated GEMM** (`phase14_gemm.json`; the 20 convolutions' shapes, FMA, unpacked): 1 P-core 32.1 ms, 2 P-cores 17.9 ms (1.80x), 8 E-cores 25.4 ms (1.27x, wide interval [0.92, 1.93]), 10 mixed static 15.2 ms (2.10x),
10 mixed dynamic 12.5 ms (2.57x [2.54, 2.66]).

**Single convolutions**, medians of the profiled runs, 1 thread to 10 dynamic: stem 3.14 to 0.91 ms, layer 1 (each) 2.6 to 0.8, layer 2 2.5 to 0.8, layer 3 2.5 to 0.75, layer 4 2.95 to 0.91. All
network stages scale about equally (3.1x to 3.5x), so neither partitioning is a weak spot. All 20 are in the JSON.

## Power mode: "Best performance"

Supplementary run (`phase14_best_performance.json`, 8 processes x 10 rounds): fused FMA, **AVX2 MaxPool**, planned memory; mains power and power mode checked before each process. "Variation" is the
standard deviation over mean of the process medians. The last column is the original scaling run, which used the reference MaxPool.

| Threads | median ms | mean | P95 | inferences/s | variation | speedup [95 % CI] | original run |
|---|---|---|---|---|---|---|---|
| 1 P-core | 40.3 | 40.0 | 42.5 | 24.8 | 2.3 % | 1.00 | 1.00 |
| 2 P-cores, static | 22.9 | 22.9 | 25.9 | 43.6 | 1.7 % | 1.77 [1.71, 1.78] | 1.72 [1.63, 1.75] |
| 4 mixed, dynamic | 20.4 | 20.7 | 25.4 | 48.9 | 5.4 % | 1.96 [1.85, 2.02] | 1.84 [1.77, 1.88] |
| 8 mixed, dynamic | 15.4 | 15.6 | 22.8 | 64.7 | 4.9 % | 2.54 [2.49, 2.73] | 2.32 [2.25, 2.34] |
| 10 mixed, dynamic | 14.4 | 14.7 | 20.4 | 69.4 | 3.4 % | 2.72 [2.66, 2.83] | 2.51 [2.46, 2.57] |
| 12 mixed, dynamic | 14.4 | 14.5 | 35.2 | 69.3 | 3.2 % | 2.74 [2.67, 2.87] | 2.52 [2.47, 2.64] |

* The last two columns differ in MaxPool kernel as well as power mode. The only comparison with the same MaxPool is 10 threads against 1 in `phase14_serial.json` (separate memory): 2.46x [2.44, 2.55] there,
  2.72x here. The convolutions alone, which MaxPool does not affect, scale the same as in the original scaling run: 1.87, 2.01, 2.83, 3.20, 3.32x here for 2, 4, 8, 10, 12 threads, against 1.85, 2.05, 2.74, 3.17, 3.30x.
  The power mode therefore does not change the scaling materially; a gain of up to about 10 % at 10 threads cannot be excluded.
* 10 threads beat 2 by 1.58x [1.50, 1.61] (original run: 1.50x [1.43, 1.55]). 12 against 10 is 1.01x [1.01, 1.03] with the same median and a higher P95: no useful gain.
* Do not read a millisecond gain into this: one thread took 40.3 ms here and 37.9 ms in `phase14_serial.json` with the same kernels. The two runs were about an hour apart, not interleaved.
* With 4 threads the latency rose from 19.4 to 22.1 ms over the eight processes; the cause was not measured.

## Why scaling stops

From the profiled runs of the scaling experiment (ms per inference):

| | 1 thread | 4 static | 4 dynamic | 10 dynamic |
|---|---|---|---|---|
| convolutions | 42.1 | 32.0 | 20.5 | 13.3 |
| everything else (one thread) | 4.7 | 4.8 | 4.7 | 4.8 |
| CPU time of all workers in the convolutions | 42.1 | 84.0 | 72.5 | 116.3 |
| busiest worker / average worker | - | 1.47 | 1.04 | 1.03 |
| barrier waiting, average worker | - | 5.1 | 1.4 | 0.5 |
| wake-up delay, average worker, sum of 20 jobs | - | 0.5 | 0.3 | 0.65 |

1. **Load imbalance** is what ruins the static schedule: P-cores wait for E-cores. With dynamic scheduling it is 2 to 4 %.
2. **Serial operators** are 10 % of the one-thread time and 26 % at 10 threads. More than half of that was the reference MaxPool. Selecting the Phase 10 AVX2 kernel, which changes one thread by only 1.06x, takes 10 threads from
   17.7 to 15.4 ms (2.29x to 2.64x against the same baseline, `phase14_serial.json`). No operator was parallelised for this.
3. **Synchronisation** is small: waiting plus wake-up is about 1.2 of 13.5 ms at 10 threads.
4. **The cores deliver less together than separately.** The CPU time spent in the convolutions grows 2.8 times from 1 to 10 threads. Slower E-cores explain a part: with the measured 0.41, ten cores would be worth 5.3 P-cores, but the
   convolutions run only 3.2x faster. To see whether memory is needed to explain the rest, `phase14_compute.json` runs *independent* GEMMs that fit in the L1 caches: they too reach only 3.0x [2.6, 3.8] with 10 threads. Work without memory traffic
   or synchronisation therefore falls short by a similar amount, which is consistent with lower clock frequencies when many cores are active on a power-limited laptop CPU. Clock frequency was not recorded, and the
   compute experiment is noisy.

Memory bandwidth and shared-cache contention may contribute, but nothing measured here isolates them, and no hardware counters were read. No claim is made.

**Threads or independent executors?** N single-threaded executors on N pinned processors (`phase14_streams.json`, `phase14_streams_repeat.json`; the repeat was made because other processes were active in two runs of the first) reach
2.43x throughput with 10 and 2.44x with 12, about the same as one executor with that many threads (2.51x, 2.52x; separate experiments). But each inference then takes about 256 ms instead of 18. On this machine
threads inside one inference give the lower latency without a visible loss of throughput.

## Overheads

* Starting a job: 0.6 us with 2 workers and 16 to 25 us with 6 to 12 while they spin; 170 to 510 us once they sleep (`phase14_pool.json`). Two of the six processes ran with 19 to 35 % background load, so the intervals are wide.
* Creating a pool: 0.4 ms (2 workers) to 1.5 ms (12). Executor creation: 4.9 ms with one thread, 6.1 ms with 10.
* Spin time (0, 20, 100, 1000 us) makes no measurable difference for back-to-back inferences (`phase14_spin.json`); 100 us stays.
* Memory: the fused workspace is one 128 KiB panel per worker, 1.25 MiB with 10 threads. The im2col workspace, intermediates and packed weights do not depend on the thread count. Thread stacks are not counted.
* One-thread latency against the previous commit: ratios 0.999 to 1.007 on five backends, every interval including 1 (`phase14_singlethread.json`).

## Recommendations for this machine

* Lowest latency: `--threads 10 --affinity mixed --schedule dynamic --maxpool avx2` with the fused FMA backend.
* Best use of CPU time: `--threads 2 --affinity pcores` with the static schedule.
* Do not use the static or round-robin schedule on mixed cores. They stay available as experiments, and static remains the library default because it is at least as good on equal cores and its work assignment is deterministic.

## Limitations

* One laptop, one model, batch 1, no control over temperature. Only one supplementary experiment was run in the power mode "Best performance"; "Balanced" was not measured. Energy was not measured.
* Not tested on a CPU with one core type, several processor groups or several NUMA nodes; those cases are covered by synthetic topologies only. NUMA information is reported but not used.
* No automatic choice of threads, affinity or schedule; no weighted static schedule.
* Operators other than convolution are single-threaded, and so is `ConvBackend::Direct`.
* The thread count includes the caller, whose affinity changes during a pinned `run()`.
* No race detector was available (see above).
* With profiling on, the im2col/GEMM split of a multithreaded node is the calling thread's share only.

## Reproducing

    python benchmarks/phase14_threads.py scaling --processes 10 --output out.json
    # other experiments: pool gemm affinity schedules stacks streams spin serial compute; bestperf needs the power mode "Best performance"
    python benchmarks/phase14_threads.py singlethread --processes 12 --reference-build <build dir of e349dac> --output out.json
    ctest --preset release -R "thread_pool|gemm_parallel|executor_threads"
