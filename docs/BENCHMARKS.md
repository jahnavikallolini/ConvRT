# ConvRT benchmarks (Phase 5)

This phase **measures** the current scalar, single-threaded reference runtime. Nothing in the inference path was
optimised. The only change to production code is the optional per-node profiling hook on `Executor`.

## Build and run

From an "x64 Native Tools" / Developer prompt (the benchmark needs `artifacts/model/resnet18.cvrt`):

    cmake --preset release
    cmake --build --preset release
    build\release\convrt_benchmark.exe --output benchmarks\results\baseline_release.json

Run the correctness tests first (`ctest --preset release`), and do not run other CPU-heavy work during a measurement.
Debug builds work but print a warning: their numbers are not a baseline.

| Option | Default | Meaning |
|---|---|---|
| `--model <path>` | `artifacts/model/resnet18.cvrt` | model to benchmark |
| `--warmup <n>` | 2 | warm-up runs per repetition, excluded from statistics (0 allowed) |
| `--iterations <n>` | 10 | measured runs per repetition, at least 1 |
| `--repetitions <n>` | 3 | independent repetitions, at least 1 |
| `--profile-iterations <n>` | 3 | separate profiled runs per repetition, 0 skips profiling |
| `--seed <n>` | 0 | input seed |
| `--output <path>` | none | JSON report |

Invalid, zero (where not allowed), negative, non-numeric or over-large (above 1,000,000) counts are rejected with exit code 2.

CTest runs `benchmark_support` (unit tests plus the executor profiling hook) and `benchmark_smoke` (one repetition, one
measured run, one profiled run). It never runs a real benchmark.

## Methodology

* Each **repetition** is independent: it loads a fresh `Model`, creates a fresh `Executor`, times the first `run()`, runs
  the warm-up, then the measured runs. Load, construction and first run are reported separately from steady state. The
  first repetition's load may benefit from, or pay for, a cold OS file cache; the model is read in full either way.
* Every measured run is timed individually with `std::chrono::steady_clock` around `Executor::run()` only. A run takes
  seconds, so timer resolution and call overhead are negligible; batching runs would only hide the run-to-run variance.
* The input (`splitmix64`, uniform in [-1,1), seed 0 by default, shape [1,3,224,224] float32) is generated once, before
  any timing, and is the same for every run. It is not a PyTorch reference input; numerical correctness is the job of the
  tests.
* After each run, outside the timed region, the logits are checksummed (FNV-1a 64 over the float bit patterns) and
  checked for finiteness. All runs of all repetitions, profiled or not, must produce the same checksum; otherwise the
  benchmark exits with an error.
* **Statistics** are over all measured samples pooled across repetitions (nothing is discarded) and per repetition:
  min, median, mean, sample standard deviation, max, and nearest-rank P90/P95/P99. A percentile is only reported when
  the sample can support it (P90 needs 10 samples, P95 20, P99 100); otherwise it is `null` in JSON and `n/a` on screen.
  Throughput is sequential batch-1 inferences divided by the total measured time.
* With few samples, differences between runs or builds are not statistically meaningful. The default (3 x 10) is for a
  quick baseline, not for detecting small changes; raise `--iterations` and `--repetitions` for that.

## Profiling

`Executor::enable_profiling(true)` makes `run()` read a steady clock around every node and store the nanoseconds in
`node_nanoseconds()` (indexed by node position). It is off by default: the unprofiled path costs one branch per node, and
profiled and unprofiled runs use the same code and give bit-identical results (tested). No timers exist inside the
kernels, so a node's time includes its dispatch and shape bookkeeping.

The benchmark profiles in separate runs after the latency runs. The clock reads add overhead (two per node, tens of
nanoseconds against milliseconds per convolution, so tiny here but nonzero), so **profiled runs are never used for the latency
figures**; the report shows the profiled run time next to the unprofiled one only to quantify that difference. Per-operator
rows sum the nodes' mean times; the percentage is the share of the summed node time.

## Memory

| Figure | Kind |
|---|---|
| `.cvrt` file size, weight block size, intermediate storage, input and output tensor bytes | exact, taken from the file, the model and the executor |
| working set, peak working set, private bytes | measured with `GetProcessMemoryInfo` at five points of repetition 0 |

The working-set figures include everything in the process (the C runtime, the loader's temporary buffers, and so on), and
the peak is the process lifetime peak up to that point. Weights plus intermediates is the runtime's explicitly managed storage;
it is not total process memory.

## Reproducibility metadata

The JSON report (`schema: convrt-benchmark-1`) records the timestamp, CPU brand string, logical and physical processor
counts, compiler, build configuration, whether `NDEBUG` is defined, model path, size and SHA-256 (computed with Windows
CNG), configuration, methodology text, startup timings, steady-state statistics, every repetition (with all latency samples),
profiling results per operator and per node, memory, and the output checksum. The runtime is single-threaded by default (`--threads`, Phase 14); the logical
processor count is informational (this machine's cores are not equally performant: it is a hybrid CPU).

Apart from timestamps, timings and memory readings, the report is deterministic for a given configuration (the same
serializer, key order and number format every time).

## Limitations

* One machine, one model, batch 1; run-to-run noise from turbo, thermal and background activity on a laptop CPU is not
  controlled (no affinity pinning or power-plan changes).
* The scalar reference kernels are deliberately unoptimised, so the baseline says how slow the starting point is, not how
  fast ConvRT can be.
* Debug numbers are only for smoke testing.
