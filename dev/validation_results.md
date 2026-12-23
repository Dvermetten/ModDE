# Validation results

Results of the 1.0 validation campaign (Phase 4, 2026-11-19, and Phase 4b, 2026-11-20 to 11-24).
The plan behind them, with the test strategy referred to as "plan §…", is archived in
[archive/03_module_validation.md](archive/03_module_validation.md). The user-facing summary is
`docs/validation.md`. New modules (Phase 6) add their validation results here.

## 1. Logging validation (plan §5.3a): passed
`tests/test_logging.py`: for every evaluation (initial candidates, trials, oppositional jumps) the
reported `curr_F`, `curr_CR`, `corrected`, `CS`, `ED` belong to the evaluated individual, with
per-point and vectorised objectives. A full ioh log (trigger ALWAYS) has one row per evaluation
and the watched values equal those seen by the objective. Evaluation counts equal the budget in
per-point, batch and ask-tell mode.

## 2. Interaction matrix (plan §5.3): no incompatible pairs
Baseline + 35 options alone + 541 cross-module pairs; BBOB f1/f8/f15/f21, d = 5, 20, 10 runs,
budget 2000·d; 46 160 runs, all completed without error. Interaction = deviation of the pair's
ECDF-AUC from the sum of the separate effects; significant if |I| ≥ 0.02 and |z| > 3.29.
Results page: `docs/interactions.md` (generated from `docs/data/interactions_*.csv`).

| Class | Pairs |
|---|---|
| compatible | 460 |
| no effect | 67 (58 involve `mutation_use_weighted_F` or `use_jso_caps`, which do nothing without a reference term / adaptation; 9 are bound corrections with `mutation_n_comps = 0`, whose donors never leave the domain) |
| synergy | 11 (TARGET/BEST base with reference terms, p-best, archive, SHADE; reference terms with `n_comps = 0`) |
| mixed | 2 |
| conflict | 1 (`mutation_base = BEST` + `mutation_n_comps = 0`: every donor is the best point) |
| incompatible | 0 |

- **`mutation_n_comps = 0` (D-A6):** works with a reference term; alone it is worse than classic DE (crossover only); with a BEST base it conflicts. Kept in the API with a resolution warning; ConfigSpace range stays {1, 2}.
- Alone versus classic DE: `mutation_base = BEST` better; TARGET base, RAND/BEST reference, `n_comps` 0 and 2 worse; all other options neutral or without effect. The TARGET/reference options are only worse *alone*; together they form the strong current-to-X variants.
- Study code and raw data: local only (`dev/studies/interactions/`).

## 3. Reference-variant validation (plan §5.4): all four presets validated (D-D14)
modde presets vs modde's own independent NumPy implementations written from the papers (no shared
code with the core, spec or registry; no third-party code). BBOB f1-f24, d = 5, 20, 25 runs per
function, budget 2000·d; 9 600 runs.

| Variant | d | Final precision ▲ / ▼ / ≈ | Anytime ▲ / ▼ / ≈ | Mean AUC modde / reference |
|---|---|---|---|---|
| DE | 5 | 0 / 1 / 23 | 1 / 1 / 22 | 0.139 / 0.138 |
| DE | 20 | 0 / 0 / 24 | 0 / 0 / 24 | 0.031 / 0.031 |
| jDE | 5 | 1 / 0 / 23 | 1 / 0 / 23 | 0.102 / 0.100 |
| jDE | 20 | 2 / 0 / 22 | 0 / 0 / 24 | 0.047 / 0.048 |
| SHADE | 5 | 0 / 1 / 23 | 2 / 0 / 22 | 0.103 / 0.102 |
| SHADE | 20 | 1 / 2 / 21 | 0 / 2 / 22 | 0.064 / 0.064 |
| L-SHADE | 5 | 0 / 0 / 24 | 2 / 0 / 22 | 0.126 / 0.126 |
| L-SHADE | 20 | 2 / 0 / 22 | 2 / 0 / 22 | 0.049 / 0.049 |

(▲/▼ = modde significantly better/worse, uncorrected α = 0.05; about 1.2 false positives per row expected.)
After a Holm correction only SHADE d = 20 f24 (modde worse) and jDE d = 5 f1 (modde better) remain; the
SHADE difference does not replicate on 25 fresh seeds (p = 0.057, medians 105.8 vs 104.3). Report and
code: local only (`dev/studies/reference_variants/`).

## 4. CEC2014 / CEC2017 against published results (Phase 4b, 2026-11-20)

**Functions.** The organisers' official C code, compiled unmodified (MSVC) and called through ctypes;
an `ioh.wrap_problem` version sets bounds [-100, 100]^d and the optimum. Checks before use, all passed:
the DLL agrees with the official example programs (118 values); `f(x*) = 100·F` for all 284
function/dimension pairs; batch evaluation equals per-point evaluation; the ioh-wrapped problem equals the
raw function, and a modde run on it is identical to the batch run. Findings about the official code:
- **CEC2017 F9 (Levy)** does not have its optimum at the shift vector `o`: its matrix is not orthogonal
  (condition number 2), so the minimum `z = M(x − o) = 1` is at `x* = o + M⁻¹·1` (inside the bounds,
  f = 900 exactly).
- The CEC2017 code reads its data with `%Lf`. That is only correct where `long double` is `double`
  (MSVC); on GCC/Linux the `%lf` fix from jSO's copy is needed. Apart from this and the deleted F2,
  jSO's copy is identical to the official code.

**Protocol** as in the competitions: 51 runs, MaxFES = 10000·d, d = 10, 30, 50, error recorded at
(0.01 … 1.0)·MaxFES, errors below 1e-8 are 0. The reference is the **published raw data** (14 × 51 per
function, from the competition archives), compared per function with a Mann-Whitney test (α = 0.05,
`+/=/-` = modde better / no difference / worse; Holm over the functions). 9 000 runs, about 3 hours.

| Comparison | d | + / = / − | Significant after Holm |
|---|---|---|---|
| `L-SHADE` vs L-SHADE (CEC2014) | 10 | 1 / 24 / 5 | F22, F29 |
| | 30 | 3 / 21 / 6 | F9, F10, F18, F30 |
| | 50 | 6 / 21 / 3 | F6, F10, F17, F23 |
| `jSO-like` vs jSO (CEC2017, 29 functions) | 10 | 2 / 13 / 14 | 12 functions |
| | 30 | 1 / 11 / 17 | 10 functions |
| | 50 | 1 / 9 / 19 | 14 functions |

**L-SHADE: modde implements the paper; the published runs used a different archive.** The final errors
largely agree, but mid-run modde converged somewhat later on most functions (e.g. CEC2014 F1, d = 10, median
error at 20 % of the budget: 637 vs. 100). Tanabe's original code (in the CEC2014 archive,
`LSHADE_CEC2014/lshade.cc`) copies the child into the population *before* archiving, so the archive
receives the **successful trial vectors** instead of the replaced parents (KI-48). Brest et al. fixed this
in jSO (`// jSO` comment). Test with modde's own reference implementation (Phase 4, §3) in both variants,
on fresh seeds:

| vs. published L-SHADE | d = 10 (30 functions): final + / = / −; anytime cells different | d = 30 (8 functions) |
|---|---|---|
| modde `L-SHADE` | 1 / 24 / 5; 47 of 420 | 1 / 4 / 3; 36 of 112 |
| reference, paper archive (parents) | 0 / 24 / 6; 48 of 420 | 1 / 4 / 3; 31 of 112 |
| reference, Tanabe's code (children archived) | 1 / 25 / 4; **3 of 420** | 1 / 7 / 0; **3 of 112** |
| modde vs. reference (paper archive) | 0 / 29 / 1; **0 of 420** | 0 / 8 / 0; **0 of 112** |

So modde behaves exactly like the paper-faithful reference, and the archive detail accounts for the
whole anytime gap to the published data. **The L-SHADE preset is validated as an implementation of the
paper** (D-D14). Whether to offer the code's archive variant as an option is open (D-D15).

**Follow-up (2026-11-24): modde with `archive_content = "TRIALS"` (D-D15 decided (b)).** The same protocol
(51 runs, all 30 functions, fresh run of modde's L-SHADE preset with the option), against the published data:

| d | `PARENTS` (default): final + / = / −; anytime cells different | `TRIALS`: final + / = / −; anytime cells different |
|---|---|---|
| 10 | 1 / 24 / 5; 47 of 420 | 2 / 24 / 4; **4 of 420** (F22, F23) |
| 30 | 3 / 21 / 6; 81 of 420 | 1 / 28 / 1; **16 of 420** |
| 50 | 6 / 21 / 3; 78 of 420 | 2 / 26 / 2; **17 of 420** |

The anytime gap disappears (mean log10 ratio of median errors at 5–50 % of the budget: +0.13 → +0.01/+0.02).
The few remaining cells are concentrated on F10 (shifted Schwefel), F23 and a handful of others, with no
direction. With `TRIALS`, modde reproduces the published L-SHADE runs. Script: `trials_analysis.py`
(→ `reports/trials_check.txt`).

**jSO-like is an approximation, as documented**, and does worse than jSO. Reading jSO's code shows four
missing mechanisms rather than the two noted in the preset: the memory slot fixed at 0.9, the linearly
decreasing p (0.25 → 0.125), **averaging each new memory value with the old one** (`(Lehmer + old)/2`)
and **pbest ≠ target during the first half**. A faithful jSO preset needs these modules (FR-10, Phase 6).

Scripts, data and generated reports: `dev/studies/cec/` (local only): `build.bat`, `cec.py`,
`validate_functions.py`, `study.py`, `analyze.py` (→ `reports/README.md`), `check_archive.py`,
`archive_analysis.py` (→ `reports/archive_check.txt`).

## 5. Phase 6, M6.1: jSO and iL-SHADE presets against published results (2026-11-25)

The new exact presets `jSO` (CEC 2017 code) and `iL-SHADE` (CEC 2016 code, evaluated on CEC 2014 as in
the authors' raw data) were run with the protocol of §4: 51 runs, MaxFES = 10000·d, d = 10, 30, 50,
14 checkpoints, Mann-Whitney per function and checkpoint, Holm over the functions. Build: phase6 M6.1.

**Rounding.** The published jSO and iL-SHADE raw files store errors with 6 significant digits. Comparing
full-precision modde errors with them gives spurious "differences" on functions whose runs end on (almost)
the same value (CEC2017 F20, F22, F23, F25, F27): ties in the published data become strict orderings.
modde's errors are therefore rounded to the same 6 digits (`f"{v:.5e}"`) before the test. The same artifact
affected the `jSO-like` numbers in §4; the `jSO-like` rows below are recomputed with rounding.

| Comparison | d | final + / = / − | Holm | anytime cells different |
|---|---|---|---|---|
| `jSO` vs jSO (CEC2017, 29 functions) | 10 | 0 / 24 / 5 | F7, F15 | **2 of 406** (F1, F3) |
| | 30 | 0 / 27 / 2 | – | **1 of 406** (F9) |
| | 50 | 1 / 25 / 3 | – | **7 of 406** (F23, F24, F27) |
| `jSO-like` vs jSO (for comparison) | 10 | 1 / 16 / 12 | 10 functions | 119 of 406 |
| | 30 | 0 / 14 / 15 | 7 functions | 222 of 406 |
| | 50 | 0 / 11 / 18 | 13 functions | 241 of 406 |
| `iL-SHADE` vs iL-SHADE (CEC2014, 30 functions) | 10 | 0 / 29 / 1 | – | **2 of 420** (F1, F2) |
| | 30 | 0 / 30 / 0 | – | **3 of 420** |
| | 50 | 1 / 29 / 0 | – | **2 of 420** (F7) |

Mean log10 ratio of median errors at 5–50 % of the budget: +0.00 … +0.02 for both new presets (jSO-like:
−0.16 … −0.29). **Both presets reproduce the published runs** over the whole run, not only at the end.
The two final-error differences of jSO at d = 10 that survive Holm (F7, F15) have no anytime counterpart
and are small; with 29 functions × 3 dimensions, a few are expected. The missing mechanisms named in §4
(fixed slot, linear p, memory averaging, pbest ≠ target) plus the code details found while implementing
them (KI-50: F redraw in the same slot, numeric terminal CR) close the jSO gap completely.

Script: `m61_analysis.py` (→ `reports/m61_check.txt`); runs via `study.py --preset jSO|iL-SHADE`.

## 6. Phase 6, M6.3: LSHADE-RSP and L-SRTDE-like (2026-12-01)

Protocol of §4/§5 on CEC2017 (51 runs, 14 checkpoints, Mann-Whitney, Holm; modde's errors rounded to
6 significant digits). Script: `m63_analysis.py` (→ `reports/m63_check.txt`).

**LSHADE-RSP.** The authors' CEC 2018 package contains the code and the raw results of the paper. Three
findings about them (KI-53):
1. **The code does not reproduce the published files** (run here, unmodified apart from the dimension
   loop, `rsp_ref/`): final results agree (+1/=27/−0 at d = 10 and 30), but 50 and 84 of 392 checkpoints
   differ, so the paper's runs came from a different version.
2. The code measures the error against `f(o)`, the value at the shift vector. For F9 the optimum is not
   at `o` (KI-49), so its F9 errors are too small by 1.44 / 3.26 / 5.08 (d = 10 / 30 / 50) and clipped
   at 0: every run "solves" F9 by 30 % of the budget. F9 is left out of these comparisons.
3. The code zeroes errors ≤ `10E-8` = 1e-7, not 1e-8; modde's errors are zeroed at 1e-7 for the comparison.

Against **our run of the code** (28 functions):

| d | final + / = / − | Holm | anytime cells different | log10 median ratio 5–50 % |
|---|---|---|---|---|
| 10 | 0 / 26 / 2 | – | **13 of 392** (F1, F3, F6, F15, F26) | +0.03 |
| 30 | 2 / 25 / 1 | – | **22 of 392** | +0.02 |

This is the level of the validated L-SHADE (`TRIALS`: 4, 16, 17 of 420). Against the published files:
final +2/=25/−1, +1/=27/−0, +2/=19/−7 (d = 10, 30, 50; Holm: F25 at d = 50), anytime 54, 89, 98 of 392 —
as far from them as the authors' own code is. **The preset reproduces the LSHADE-RSP code.**

How the remaining gap was narrowed down (d = 10, code variants compiled from the authors' file, each
compared with the original code and with modde): excluding the target from r1/r2 (v1), modde's archive
capacity `A·λ` (v2), modde's archive update "append, then remove random members" (v4), rounding the
p-best pool (v5) and uniform instead of rank-based r1/r2 (v6) each change the code by 0–2 of 406 cells,
and modde's distance to every variant stays the same; the rank selection changes modde and the code by
the same amount (+0.21 / +0.19). Per generation, success counts, sampled F and CR, the memories, the
pool size and the archive share agree within noise (traced on F1). modde's jSO preset agrees with a run
of the jSO code (1 of 406 cells, +0.01). The aggregate gap of +0.10 before the corrections came almost
entirely from the F9 artifact. What is left (F1, F3: modde about half a generation behind at some
checkpoints) was not traced further.

**L-SRTDE-like** vs the published L-SRTDE runs (CEC 2024 code, 25 runs; 1000 checkpoints, of which the
14 standard ones are used; informational, the preset is an approximation, KI-52):

| d | final + / = / − | Holm | anytime cells different | log10 median ratio 5–50 % |
|---|---|---|---|---|
| 10 | 3 / 19 / 7 | 8 functions | 167 of 406 | +0.92 |
| 30 | 1 / 8 / 20 | 20 functions | 247 of 406 | +0.26 |

modde's single-population version converges much later and ends worse on most functions at d = 30:
L-SRTDE's replacement scheme (newest-trial population, front replaced in turn) carries much of its
performance. This answers one of the B5 questions in part; the adaptive components alone are not L-SRTDE.

## 7. Phase 6, M6.6: NL-SHADE-RSP (2026-12-02)

The authors' CEC 2021 code (`external/c21/nlshadersp`) was run on CEC2017 with its algorithm unchanged:
the driver in `nlrsp_ref/` calls the CEC2017 functions instead of the CEC2021 variants, records the
error at the 14 checkpoints and seeds the global generators per run (the code's `main()` seeds
shadowing locals, KI-57 (6)). 51 runs, budget 10000·d, d = 10 and 30; modde's errors are rounded to
6 digits and zeroed at 1e-7 like the code's. Script: `m66_analysis.py` (→ `reports/m66_check.txt`).

| d | final + / = / − | Holm | anytime cells different | log10 median ratio 5–50 % |
|---|---|---|---|---|
| 10 | 0 / 29 / 0 | – | **3 of 406** (F3) | +0.00 |
| 30 | 2 / 27 / 0 | – | **0 of 406** | −0.00 |

**The preset reproduces the NL-SHADE-RSP code**, closer than LSHADE-RSP (§6). The remaining
differences listed in the preset (x_r1 may equal the target in the code, rounding of the p-best pool,
archive shrinking, the CR ramp per generation instead of per trial) do not show. The code quirks that
modde reproduces as options (`memory_F_record = LAST`, `memory_no_success = RESET`,
`memory_terminal_CR = RESET`, adaptive `p_A` with the code's averaging, KI-54, KI-57) are part of the
preset.

