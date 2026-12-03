# modde benchmarks

Windows-10-10.0.26300-SP0, Intel64 Family 6 Model 186 Stepping 3, GenuineIntel, Python 3.11.9, MSVC 1939, modde 1.0.0a1. Best of 3 repetitions unless stated.

## Core overhead per evaluation

| Configuration | d | µs / evaluation | ns / coordinate |
|---|---|---|---|
| classic DE | 2 | 0.47 | 236.1 |
| classic DE | 10 | 0.71 | 71.0 |
| classic DE | 50 | 1.41 | 28.3 |
| classic DE | 100 | 2.30 | 23.0 |
| L-SHADE | 2 | 0.48 | 242.5 |
| L-SHADE | 10 | 0.51 | 51.2 |
| L-SHADE | 50 | 1.62 | 32.5 |
| L-SHADE | 100 | 3.33 | 33.3 |
| jDE + eigen crossover | 2 | 0.49 | 245.2 |
| jDE + eigen crossover | 10 | 0.66 | 65.9 |
| jDE + eigen crossover | 50 | 4.36 | 87.1 |
| jDE + eigen crossover | 100 | 13.65 | 136.5 |

## Repeated full runs: new vs 0.0.4

| Configuration | Problem | d | 0.0.4 (25 runs) | new (25 runs) | speed-up |
|---|---|---|---|---|---|
| classic DE | BBOB f1 | 10 | 2.26 s | 0.59 s | 3.8× |
| classic DE | BBOB f1 | 20 | 4.93 s | 1.58 s | 3.1× |
| classic DE | BBOB f15 | 10 | 3.59 s | 1.72 s | 2.1× |
| classic DE | BBOB f15 | 20 | 8.80 s | 5.77 s | 1.5× |
| L-SHADE | BBOB f1 | 10 | 15.96 s | 1.18 s | 13.5× |
| L-SHADE | BBOB f1 | 20 | 49.89 s | 1.95 s | 25.6× |
| L-SHADE | BBOB f15 | 10 | 18.57 s | 1.81 s | 10.3× |
| L-SHADE | BBOB f15 | 20 | 55.77 s | 6.35 s | 8.8× |

## Batch vs one call per point

| Objective | d | time (budget 2000·d) |
|---|---|---|
| one call per point | 10 | 0.116 s |
| vectorised (batch) | 10 | 0.013 s (8.8× faster) |
| one call per point | 50 | 0.381 s |
| vectorised (batch) | 50 | 0.149 s (2.6× faster) |

## Cost of the ioh wrapper

| Objective | d | time (budget 2000·d) |
|---|---|---|
| plain vectorised NumPy | 10 | 0.017 s |
| wrapped as ioh problem (default) | 10 | 0.089 s |
| plain vectorised NumPy | 50 | 0.252 s |
| wrapped as ioh problem (default) | 50 | 0.442 s |

## Exact budget capping

| Budget | time |
|---|---|
| 200 000 (multiple of λ = 100) | 0.184 s |
| 200 037 (last generation capped) | 0.121 s |

## Reading the numbers (2026-11-19)

- **D-A19 target (≈ 20× vs 0.0.4):** met for adaptive configurations (L-SHADE 9–26× over 25 full runs), not for plain DE (1.5–4×). 0.0.4's plain DE was already mostly vectorised NumPy, and on BBOB f15 the ioh evaluation (two d × d rotations per point) dominates both versions. As decided in D-A19, no complexity was added to chase the last factor.
- **Core overhead** stays at 0.5–3.3 µs per evaluation for classic DE and L-SHADE. Eigenvector crossover is the expensive module at high d (one eigendecomposition per generation): 14 µs per evaluation at d = 100.
- **Batch evaluation** is 2.6–8.8× faster than one Python call per point (D-A11).
- **ioh wrapping** (the default for plain functions, D-B3) costs ≈ 3.6 µs per evaluation, because ioh calls the Python function once per point. For cheap, vectorisable objectives, `wrap=False, vectorized=True` is the fast path; the docs say so.
- **Exact budget capping** (D-A21) has no measurable cost (the difference is noise), so the budget is always exact.

Regenerate with `python benchmarks/benchmark.py` on an otherwise idle machine.

## Phase 6 CPU-time check (M6.0, D-F5)

`benchmarks/overhead.py ab --ref <python with 1.0> --new <python with the new build>`
compares two builds measurement by measurement (ABBA order, persistent workers pinned to one
performance core, each measurement ≥ 0.2 s) and reports the median ratio per configuration.
Limits: 5 % overall (geometric mean over all configurations and d), 10 % per configuration (geometric mean over d), 25 % per single measurement.

**Noise on the development laptop (2026-11-24).** i7-1365U (2 performance + 8 efficiency
cores), Balanced power plan, background load (cloud sync) of 40–80 %. A/A runs, the same build
as ref and new:

| Method | Spread between identical builds |
|---|---|
| separate passes per build, unpinned | up to ±30 %, median/minimum spread up to 200 % |
| separate passes, pinned to one performance core | mostly 0.3–5 %, the first configuration ±20 % (turbo at the start of each pass) |
| ABBA per measurement, pinned (final method) | ±5–20 % under the background load |

**Limits from four A/A runs** (final method, 8 pairs each, same session conditions):

| Level | A/A noise | Limit |
|---|---|---|
| overall: geometric mean of the 24 median ratios | −3.0, +0.3, −1.7, −0.2 % (bootstrap within runs: 95th percentile 3.5 %, 99th 4.5 %) | 5 % |
| per configuration: geometric mean over d = 2…100 | max 8.5 %, 90th percentile 6.3 % | 10 % |
| single measurement (configuration × d) | median 3.2 %, 95th percentile 14.6 %, max 21.1 % | 25 % |

A slowdown confined to one configuration is therefore found from about 10 %, one that affects
all configurations from about 5 %. Single measurements only catch gross regressions. Tighter
limits need a quieter machine (run an A/A comparison there first) or instruction counts.


**M6.1 + M6.2 vs 1.0 (2026-11-25).** Generalised success-history memory, pbest options, non-linear
reduction and restarts (all off in these configurations), same laptop and method:

| Configuration (all d) | change |
|---|---|
| DE | +0.5 % |
| jDE | +1.5 % |
| SHADE | +4.0 % |
| L-SHADE | +1.6 % |
| jSO-like | +1.6 % |
| jDE + eigen crossover | +1.5 % |
| **overall** | **+1.8 %** (passed) |

Largest single measurement: +6.9 % (jDE + eigen, d = 10). SHADE is slower at all four dimensions
(+2…+7 %, middle 50 % of ratios above 0), so this is probably a real but small cost of the general
memory update (weights by kind, smoothing, terminal handling) rather than noise; it is within the limits.

**M6.3 vs 1.0 (2026-12-01).** Rank-based donor selection, success-rate p and F, extra fixed slot and
actual-CR memory (all off in these configurations). The 1.0 reference was rebuilt from `4cc12b5` (the
scratchpad copy had been removed by Windows temp cleanup); same laptop and method:

| Configuration (all d) | change |
|---|---|
| DE | −2.7 % |
| jDE | −0.8 % |
| SHADE | −2.7 % |
| L-SHADE | +1.6 % |
| jSO-like | +1.3 % |
| jDE + eigen crossover | −0.6 % |
| **overall** | **−0.7 %** (passed) |

Largest single measurement: +7.5 % (jSO-like, d = 50). SHADE's +4.0 % in the M6.2 check is −2.7 % here
with an unchanged SHADE path, so that difference was mostly noise between sessions.

**M6.4 vs 1.0 (2026-12-01).** Per-generation crossover choices, eigen crossover probability and subset,
CR sorting (all off in these configurations). The laptop was busier than for M6.3 (reference times
30–60 % higher), so the check was run twice:

| Configuration (all d) | run 1 | run 2 (final build) |
|---|---|---|
| DE | −3.4 % | −4.2 % |
| jDE | −1.1 % | −4.1 % |
| SHADE | −1.0 % | +2.7 % |
| L-SHADE | +1.5 % | +0.6 % |
| jSO-like | +7.5 % | +3.2 % |
| jDE + eigen crossover | +5.8 % | +3.3 % |
| **overall** | **+1.5 %** (passed) | **+0.2 %** (passed) |

The largest single measurements do not repeat (jSO-like d = 2: +14.0 % then −0.6 %; d = 100: +11.8 % then
−4.5 %; d = 10: +1.7 % then +12.1 %), so they are noise. The default path adds a few branches per
generation; with eigen crossover and the default subset `ALL` the population is used without a copy.

**M6.5 vs 1.0 and vs M6.4 (2026-12-02).** Operator scopes (every operator runs once per scope; without an
ensemble one scope with the run's settings, the 1.0 random stream). Go/no-go prototype first (D-F5), then
the final build twice against 1.0 and once against the M6.4 build (commit 774702d in its own environment):

| Configuration (all d) | go/no-go vs 1.0 | final vs 1.0 (1) | final vs 1.0 (2) | final vs M6.4 |
|---|---|---|---|---|
| DE | −0.7 % | +2.6 % | −2.5 % | +3.2 % |
| jDE | −2.6 % | +3.8 % | −0.9 % | +4.8 % |
| SHADE | +4.3 % | +1.6 % | +4.2 % | +5.0 % |
| L-SHADE | +2.8 % | +8.8 % | +6.8 % | +3.8 % |
| jSO-like | +7.6 % | +3.4 % | +8.3 % | +4.8 % |
| jDE + eigen crossover | +3.5 % | +4.5 % | +5.8 % | +3.8 % |
| **overall** | **+2.4 %** (passed) | **+4.1 %** (passed) | **+3.5 %** (passed) | **+4.3 %** (passed) |

Between "final (1)" and "(2)" the parents' fitness of the success record (only needed by the ensemble
credit) is no longer stored without an ensemble; L-SHADE at d = 2, 10 (tiny generations late in the run)
went from +13.4 / +12.0 % to +10.4 / +5.8 %. Against M6.4 the cost is spread evenly over all configurations
and dimensions (+3 to +5 %), slightly above the A/A noise of the overall value (3.0 %), so M6.5 probably
costs a few percent; the quartiles of single measurements were wide (up to +23 %) on a busy laptop. All runs
pass the D-F5 limits, but the remaining margin against 1.0 for M6.6 is small.

**M6.6 vs 1.0 and vs M6.5 (2026-12-02).** Reference scale, ordered donors, adaptive archive
probability, crossover `NONE` and NL-SHADE-RSP's memory rules (all off by default; the defaults keep
the M6.5 results bit for bit). The final build against 1.0 and against the M6.5 build (commit 35f1bcd in
its own environment):

| Configuration (all d) | vs 1.0 | vs M6.5 |
|---|---|---|
| DE | −1.6 % | −2.0 % |
| jDE | −3.5 % | +0.8 % |
| SHADE | +1.9 % | +3.7 % |
| L-SHADE | +4.4 % | +2.0 % |
| jSO-like | +9.3 % | +2.7 % |
| jDE + eigen crossover | +4.7 % | +2.7 % |
| **overall** | **+2.4 %** (passed) | **+1.6 %** (passed) |

Against M6.5 the change is within the A/A noise of the overall value (3.0 %). jSO-like's +9.3 % against
1.0 is within the range M6.5 itself measured (+3.4 … +8.3 %); against M6.5 it is +2.7 %.
