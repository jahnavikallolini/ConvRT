# Phase 10 validation audit

Read-only audit of the Phase 10 numbers and claims. No kernel, test or original report was changed. New files:
`benchmarks/audit_interleaved.py` (the audit analysis), `benchmarks/results/phase10_audit_analysis.txt` (its output for both interleaved
reports) and this document. The six original Phase 10 reports are untouched.

## 1. Round selection (230 of 300)

Only `phase10_interleaved_nodetimes.json` used a selection (`analyze_interleaved.py --fast-below 200`: keep rounds whose *baseline*
end-to-end time is < 200 ms). `phase10_interleaved_endtoend.json` used all 300 rounds (its slowest baseline round was 195 ms).

**Why 70 rounds were dropped.** They are exactly rounds 0–69, one contiguous block at the start of the run, with baseline times of
253–452 ms. The laptop began in its slow power state and switched to the fast state after round 69, then stayed there (the other
230 rounds: 99–195 ms). They were not scattered outliers; they were a different machine state.

**Is the rule biased?** In principle yes: selecting on the baseline's own value is asymmetric (a round is kept because the
baseline happened to be fast, which inflates baseline/candidate for that round, a regression-to-the-mean effect), and it cannot
be defended as a criterion. In this data the two states are separated by a wide gap (≤195 vs ≥253 ms), so the rule coincided exactly
with a symmetric one: "every backend of the round ran < 200 ms" selects the same 230 rounds (identical medians to 4 digits).
Because it was chosen after seeing the data and uses one backend only, it should not be the headline. **The headline should use all
rounds.**

Predeclared rules in `audit_interleaved.py` (written before computing any ratio): `all`; `baseline<200` (the old rule);
`sym-fast` / `sym-slow` (every backend < 200 ms / ≥ 200 ms); `sym-clean` (max/min of the round's backend times ≤ 1.25, i.e. no
power-state flip inside the round). Median of per-round ratios baseline/backend with a 5,000-sample bootstrap 95 % CI:

| Run, rule | rounds | optimised MaxPool | AVX2 MaxPool |
|---|---:|---|---|
| end-to-end run, all | 300 | 1.0317 [1.0222, 1.0419] | 1.0320 [1.0185, 1.0378] |
| end-to-end run, sym-clean | 274 | 1.0306 [1.0217, 1.0408] | 1.0321 [1.0192, 1.0381] |
| node-times run, **all** | 300 | **1.0286 [1.0234, 1.0360]** | **1.0274 [1.0203, 1.0336]** |
| node-times run, baseline<200 (old) | 230 | 1.0346 [1.0241, 1.0424] | 1.0294 [1.0180, 1.0382] |
| node-times run, sym-fast | 230 | 1.0346 [1.0242, 1.0424] | 1.0294 [1.0178, 1.0383] |
| node-times run, sym-slow | 69 | 1.0235 [1.0179, 1.0280] | 1.0262 [1.0185, 1.0338] |
| node-times run, sym-clean | 287 | 1.0280 [1.0229, 1.0356] | 1.0262 [1.0198, 1.0329] |

The old selection moved the optimised-kernel estimate from 1.0286 to 1.0346 (+0.006, inside the CIs) and the AVX2 estimate from
1.0274 to 1.0294. All rules agree within their confidence intervals. The slow state alone gives 1.0235–1.0262.

**Corrected headline.** Two independent paired runs, no selection: **1.032 [1.022, 1.042]** (end-to-end run) and **1.029 [1.023, 1.036]**
(node-times run, all 300 rounds); i.e. about 1.03×, with the AVX2 kernel indistinguishable from the portable one (paired 0.997×
in the first run). The statement "1.035× / 1.029×" for the 230-round subset in `PHASE10.md` is superseded by the all-round values
above; the underlying report file is unchanged. `docs/PHASE10.md` sections 10–11 were edited to say so.

## 2. Amdahl's law versus the point estimate

* Bound if MaxPool took zero time: `1/(1 - f)` with the measured share `f` = 2.75 % (median over all 300 node-times rounds) = **1.0283**.
* Prediction from the time actually saved in the same rounds (node time of the original minus node time of the new kernel,
  per round): **1.0240** (optimised), **1.0245** (AVX2).
* Measured: 1.0317 (end-to-end run) and 1.0286 / 1.0274 (node-times run, all rounds).

The 1.0317 point estimate is 0.0034 above the bound. The per-round ratios are noisy (sd 0.10; robust sd 0.05–0.07 because of
power-state flips and scheduling), giving a standard error of the median of about 0.004–0.005 and a CI half-width of about 0.01.
So 1.0317 is **0.7 standard errors above the bound and 1.6 above the node-implied prediction of 1.024**: both lie inside the
interval and the data cannot separate them. The node-times run (1.0286, the more careful one: all rounds, per-round saved time)
sits on the bound itself. No kernel can exceed the bound by its own work, so the correct reading is "between about 1.02 and 1.03,
best estimate about 1.025–1.03, never more than 1.028 from MaxPool's own time". A true second-order gain (for example the
original's strided reads evicting cache lines the following convolution wants) cannot be excluded and was not measured; it is not
needed to explain the data. Ratio-of-medians and ratio-of-means estimators give 1.02–1.035, scattering in the same way.

No improvement beyond the theoretical bound is claimed.

## 3. Release and Debug regression

Both suites were rebuilt from the final source state (including the `test_executor.cpp` fix) and run completely, not as a subset.
Release: 12/12 passed (smoke, env_probe, loader, operators, executor 327 s, benchmark_support, benchmark_smoke, im2col, gemm_blocked,
gemm_avx2, im2col_opt, maxpool_opt). Debug: 12/12 passed (executor 1,272 s; the others as above). Python suite: 86 tests OK.
Canonical `.cvrt` validation: CRC verified, source sha256 `e4648df5...`. The Release and Debug builds produced no warnings.

## 4. Implementation audit

| Item | Evidence |
|---|---|
| Original `maxpool()` unchanged | `git diff HEAD -- src/runtime/operators/maxpool.cpp` is empty; last commit touching it is `4cc92e5` (Phase 3) |
| Portable kernel bit-identical | `maxpool_opt` (11,110 checks, bitwise `memcmp` against the original, incl. NaN/±0/±inf/padding-only), full network on seeds 0–2 (49 tensors) and 10 images; mutation tests detected both semantic mutants |
| AVX2 never runs before detection | the only call to `avx2::maxpool_planes` is in `maxpool_avx2()` after `avx2_supported()` returns true (`maxpool_kernels.cpp:117` precedes `:122`); `Executor::create` refuses the AVX2 kernel without support; tests with `ScopedAvx2Disable` |
| Unsupported hardware | `Unsupported` status, output untouched (tested for the operator and the executor, which also refuses at `run()`) |
| No heap allocation in `Executor::run()` | scratch program (not in the repo) replacing global `operator new`: **0** calls during 3 steady-state runs for each of Reference/Optimised/Avx2 MaxPool, with profiling off and on |
| `/arch:AVX2` scope | `build.ninja` Release and Debug: exactly `gemm_avx2.cpp.obj` and `maxpool_avx2.cpp.obj`; no `/fp:fast`, no OpenMP, no AVX-512, no FMA in any object (dumpbin scan) |
| Phase 5–9 reports unchanged | `git status` shows no modified or deleted file under `benchmarks/results/`; `git diff HEAD -- benchmarks/results` is empty |

The allocation check counts calls to `operator new`; a direct `malloc` would not be counted, but the runtime sources contain none.

## 5. Experimental AVX2 files

Not modified, not deleted: `src/runtime/operators/maxpool_avx2.{h,cpp}` and their CMake lines remain; the recommendation (do not adopt,
opt-in only) stands because the AVX2 kernel's extra end-to-end saving is about 0.07 ms per run, below the measurement resolution.
