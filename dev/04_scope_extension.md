# Phase 6: Cleanup and scope extension (2026-11-24; decisions D-F1 to D-F6)

Two parts: **A.** remove what 1.0 no longer needs; **B.** add the DE components
the literature uses but modde lacks. Part B is based on a literature survey
(five research tracks, about 60 sources), whose full report is
`dev/studies/reports/Missing DE modules for modde.md` (local only, D-F3; the notes are
in `dev/studies/research_notes/`). The decisions are collected at the end.

---

## A. Cleanup

### A1. Deprecate, later remove, the 0.0.4 implementation (`modde.legacy`)
D-A5 planned its removal "once the new package is stable". **Decided (D-F1):** announce
the deprecation now, without a removal version, so users have time to migrate. Done:
importing `modde.legacy` raises a `FutureWarning` (shown by default) that says it will be
removed and suggests pinning `modde==0.0.4`; README, installation, migration, index and
changelog ("Unreleased → Deprecated") say the same. The table below is the checklist for
the eventual removal; scipy stays a dependency until then.

| What | Where | Consequence |
|---|---|---|
| Legacy code | `src/modde/legacy/` (7 files) | `import modde.legacy` stops working; top-level hint in `modde/__init__.py` (`_REMOVED`) should then point to the migration guide or a pinned `modde==0.0.4` |
| Legacy tests | `tests/legacy/` (incl. `expected.json`, `create_expected.py`) | ~880 tests fewer, faster CI |
| scipy | `pyproject.toml` dependency | Only legacy and `tests/test_samplers.py` (comparison with scipy's Sobol/Halton) use scipy → move it to the `test` extra; one dependency less for users |
| Speed comparison | `benchmarks/benchmark.py`, `dev/benchmarks.md` | Compares against 0.0.4 → keep the recorded numbers, drop the live comparison (or compare against a pinned `modde==0.0.4` in a separate venv) |
| Docs | `docs/migration.md` ("Keep the old code running"), `docs/installation.md` ("The old version"), `docs/index.md` (development-version banner), changelog | Replace by "pin `modde==0.0.4`" |
| Dev notes | `dev/KNOWN_ISSUES.md` §A–D (issues of the 0.0.4 code, all fixed) | Keep as history in an archive folder; §E (reference code vs papers) stays relevant |

Timing: removal in a later release, to be decided; at least one release with the warning.

### A2. Development notes (done, D-F2)
- `01_cpp_backend.md`, `02_documentation.md`, `03_module_validation.md` (plans), the 0.0.4
  audit (`KNOWN_ISSUES_0.0.4.md`, KI-1 to KI-47) and the old phase checklist
  (`README_1.0_plan.md`) are in `dev/archive/`.
- Kept in `dev/`: `validation_results.md` (§7 of the validation plan; new modules add their
  results there), `KNOWN_ISSUES.md` (KI-48 and later), `benchmarks.md` (the speed baseline
  for D-F5, so not archived), `spec/`, `DECISIONS.md` (new section F for Phase 6),
  `FEATURE_REQUESTS.md`.
- `dev/README.md` is now a short overview with the Phase 6 progress list.
- Internal IDs (KI-, D-, FR-) in code comments and registry texts stay; the docs generator
  already strips them from user-facing pages.

### A3. Local files (not in git; for the author to decide)
| Path | Size | Note |
|---|---|---|
| `build/` | 54 MB | old scikit-build directories (also from 0.0.4) |
| `dist/`, `modde.egg-info/` | small | 0.0.4 build artefacts |
| `.cache/`, `.mypy_cache/`, `.pytest_cache/`, `.ipynb_checkpoints/` | 3 MB | caches |
| `Untitled.ipynb` | – | scratch notebook (kept on purpose so far) |
| `dev/studies/cec/external/` | 454 MB | downloaded CEC code and data; re-downloadable (sources in the study scripts) |
| `regression-snapshot-*.zip` | – | consumed; can be deleted |

### A4. Release bookkeeping
- `pyproject.toml` still says `version = "1.0.0a1"`, and the newest tag in this
  clone is `v0.0.1-beta`. If 1.0.0 is released, set the version and tag it here
  (or fetch the tag), so that `modde.__version__` and the changelog agree.
- Move "1.0.0 (unreleased)" in `docs/changelog.md` to the release date; start an
  "Unreleased" section for Phase 6.
- Pending since Phase 0/3: enable GitHub Pages; run the wheel dry run once
  (now with macOS).
- *Done (2026-12-02):* 1.0.0 released from `release/1.0.0` (tag `v1.0.0`): 12 wheels (Windows,
  Linux manylinux_2_28, macOS arm64 and x86_64; CPython 3.10–3.12) and the sdist, published by
  `.github/workflows/wheels.yml` with trusted publishing after a TestPyPI run; GitHub Pages live.
  Phase 6 continues as 1.1.0.dev0.

---

## B. Scope extension

### B0. What the survey found
- The gap is mostly **feedback machinery, not new mutation formulas.** Winners since
  jSO layer the same few signals on top of current-to-pbest/1: the evaluation
  fraction as clock, fitness ranks, the last generation's success rate, per-individual
  failure counters, and per-individual operator ids with success credit.
- **Evidence is mostly algorithm-level** (competition rankings, often not
  significant). Component-level evidence exists only for restarts (NL-SHADE-RSP-MID
  ablation), probabilistic eigen crossover (CoBiDE), distance-based weights (DISH vs
  jSO) and F/CR control in general (Tanabe & Fukunaga 2020). Removing parts of a
  winner sometimes *improved* it (EA4eig). modde's switchable modules can supply the
  missing component-level evidence: a research opportunity in itself (B5).
- **Validation is feasible** for most candidates: original C/C++ code with fixed seeds
  and per-run raw results exist for jSO, iL-SHADE, LSHADE-RSP, NL-SHADE-RSP,
  NL-SHADE-LBC, j2020, jDE100 and L-SRTDE (Suganthan's competition archives). The CEC
  harness from Phase 4b (`dev/studies/cec/`) can be reused.

### B1. Rules for every new module (unchanged pipeline, two additions)
spec → registry → C++ → tests → interaction study → docs, plus:
1. **A null setting** that leaves the current behaviour unchanged (so it can be ablated
   and the regression snapshot does not move).
2. **Constants from the authors' code**, not from papers alone and never from
   third-party ports (several ports disagree; papers and code differ, e.g. KI-48).

3. **CPU time** (D-F5): the standard configurations must not get noticeably slower.
   Limits for the core overhead per milestone (M6.0): 5 % overall (geometric mean over all configurations and d), 10 % per configuration (geometric mean over d), 25 % per single measurement. A module whose cost
   cannot be confined to the configurations that use it is redesigned.

### B2. Shared infrastructure (first, small)
| Item | Used by |
|---|---|
| Ranks of the population each generation (already sorted for p-best) | donor selection, CR sorting, removal policies |
| Success rate of the last generation (`SR`) | SR-based F and p, restarts |
| Per-individual failure counter | stagnation detection, restarts, BDVS |
| Evaluation fraction as the only clock (exists: `progress()`) | every schedule (generation counts are wrong under population reduction) |
| Per-individual operator id + success per operator (refactor of mutation/crossover dispatch) | operator ensembles, binomial/exponential mixing |

### B3. Milestones (ranked by the survey's shortlist; order decided, D-F4)

**M6.0 CPU-time check (before M6.1, small)**
- `benchmarks/overhead.py`: core overhead per evaluation (null objective, vectorised) for the
  standard configurations: classic DE, jDE, SHADE, L-SHADE, `jSO-like`, jDE + eigen crossover;
  d = 2, 10, 50, 100.
- `ab` mode compares two installed builds (the 1.0 reference in its own venv and the working
  tree) measurement by measurement in ABBA order, each worker pinned to one performance core;
  result = median of the per-pair ratios. Comparing against numbers stored from another
  session is not precise enough.
- Limits (2026-11-24): 5 % overall (geometric mean over all configurations and d), 10 % per configuration (geometric mean over d), 25 % per single measurement. They are set just above the noise of
  four A/A runs (same build twice) on the development laptop (i7-1365U, hybrid cores,
  background load): at most 3.0 %, 8.5 % and 21 % (`dev/benchmarks.md`). A quieter machine,
  or instruction counts with callgrind, would allow tighter limits.
- Every milestone runs the check before it is merged; a failed check needs a reason or a fix.

**M6.1 Generalised success-history memory → faithful jSO and JADE** (closes FR-10)
- Memory options: aggregation (arithmetic / Lehmer / generalised Lehmer with a
  schedule), smoothing with the old value (JADE c = 0.1, jSO 0.5), a fixed slot
  (jSO 0.9), weights (Δf, relative Δf, DISH distance), behaviour without successes.
- jSO's remaining pieces: linearly decreasing p (0.25 → 0.125), pbest ≠ target in the
  first half.
- Presets: `jSO` (exact), `JADE` (exact), `iL-SHADE`, `DISH`.
- Validate: jSO against its CEC2017 raw results (check that the archive contains
  `lshade.cc`; reproduce the code's terminal-CR quirk only if needed).

**M6.2 Population: non-linear reduction and restarts**
- Population-size curves: linear (now), NL-SHADE-RSP's `NP = round((NPmin − NPmax)·s^(1−s) + NPmax)`, power family; removal policy (worst / pairwise halving).
- Restart module with triggers (fitness spread < ε in part of the population, no best improvement for k·D evaluations, midpoint stagnation) and responses (full, keep best, reinitialise stagnating individuals); the population schedule restarts on the remaining budget.
- Validate: NL-SHADE-RSP, j2020 (Tier A).

**M6.3 Mutation: donor selection and success-rate control**
- Donor-selection policy per role (base, r1, r2): uniform (now), linear rank
  (LSHADE-RSP), exponential rank (L-SRTDE line), tournament; archive included or not.
- p-schedules for p-best: decreasing (jSO), increasing (LSHADE-RSP), success-rate coupled (L-SRTDE).
- F from the success rate (L-SRTDE): `F ~ N(0.4 + 0.25·tanh(5·SR), σ)`.
- Presets: `LSHADE-RSP`; an `L-SRTDE-like` approximation (its two-population replacement stays out, B4).
- *Done (2026-11-30, D-F8):* `donor_selection` / `donor_selection_roles` / `rank_pressure`,
  `pbest_sampling="SUCCESS_RATE"`, `adaptation_method_F="SUCCESS_RATE"`, plus `memory_fixed_slot="EXTRA"`
  and `memory_CR_record="ACTUAL"` found in the codes. Not done: tournament selection, ranked base vectors.

**M6.4 Crossover and repair options**
- Eigenvector crossover with a probability and from a subset (CoBiDE: 0.4, best 50 %;
  cnEpSin: nearest to the best); today it is always on.
- Crossover-rate sorting (larger CR for worse individuals); F/CR repair choices
  (regenerate / reflect / truncate; F cap 1 or 1.2).
- Binomial/exponential mix per individual (NL-SHADE-RSP): a crossover option that draws the
  crossover type per individual, so it does not need the M6.5 refactor.
- *Done (2026-12-01, D-F9):* `eigen_crossover_prob`, `eigen_crossover_subset` (+ size), `CR_sorting`,
  `crossover="BIN_EXP"` (+ `crossover_exp_prob`, `crossover_bin_CR="RAMP"`, `crossover_exp_wrap`). The
  authors' code decides the crossover type and the eigenbasis per generation, so modde does too (KI-54,
  KI-55). Not done: F/CR repair options (no author code uses an alternative).

**M6.5 Operator dispatch and ensembles** (conditional, D-F5)
- **Go/no-go first:** prototype the per-individual dispatch and measure it with M6.0. Proceed
  only if the standard configurations (one operator for everyone) pass the M6.0 limits,
  e.g. by keeping the current single-operator path and branching once per generation, not per
  individual. Otherwise drop M6.5 or redesign it.
- Refactor: per-individual mutation/crossover configuration with success feedback.
- Ensemble module: K arms (each a module configuration, optionally with its own
  memory) + assignment rule (probabilities, population shares, EPSDE keep-on-success)
  + credit rule (success counts or relative improvement, floor). Covers SaDE, EPSDE,
  MPEDE- and IMODE-style operator pools. External controllers (e.g. RL policies) can
  plug into the credit rule.
- *Done (2026-12-02, D-F10):* go (CPU check passed). Operators run per scope (run or arm);
  `ensemble`, `ensemble_assignment` (ROULETTE / SUS / SHARES), `ensemble_credit` (SUCCESS_RATE /
  IMPROVEMENT / REWARD / NONE), `ensemble_shared_FCR`, `ensemble_window`, `ensemble_floor`, with the
  rules and constants of SaDE's, IMODE's and MPEDE's code (KI-56). Not done: EPSDE keep-on-success (not
  in its code either), the published algorithms' own operators (no preset), ensemble in the ConfigSpace.

**Preset roadmap (D-F4).** `jSO`, `JADE` after M6.1; `LSHADE-RSP` after M6.3; `L-SRTDE-like`
after M6.3 (approximate); `NL-SHADE-RSP` after M6.6, since it combines non-linear reduction
(M6.2), rank-based donor selection (M6.3), CR sorting and the binomial/exponential mix (M6.4)
and the adaptive archive probability (M6.6). Its exact component list is checked against
the authors' code first. None of the presets depends on M6.5.

**M6.6 Stagnation-aware selection and small operators**
- Best-discarded-trial acceptance after k failures (BDVS / NSO); no extra evaluations.
- Ordered donors (current-to-ord_pbest), adaptive archive probability, DE/current-to-rand/1 without crossover.
- *Done (2026-12-02, D-F11):* `mutation_reference_scale` + `crossover = NONE` (current-to-rand/1, CoDE /
  MPEDE / EPSDE code), `mutation_ordered_donors`, `archive_selection = ADAPTIVE`, `pbest_exclude_until`,
  NL-SHADE-RSP's memory rules; preset `NL-SHADE-RSP` reproduces the authors' code (validation_results.md
  §7). Deferred: BDVS/NSO (no code, papers not open), SPS.

Medium priority after these: evaluating the population midpoint, diversity-driven
population size, LSHADE-cnEpSin's sinusoidal F ensemble, EPSDE pools, a local-search
hook (budget-capped), a constraint comparator (feasibility rules, ε-level) for
general constraints.

### B3a. Priors for the configuration space (D-F7)
- `get_configspace(dim, priors=False)`: opt-in sampling weights for module options (`True`: modde's
  table in `src/modde/_priors.py`; or a user mapping). Done.
- Weights from data: `dev/studies/priors/study.py` samples whole configurations uniformly
  (default 2000 per dimension, BBOB f1-f24, d = 5, 10, 20, 40, 3 instances, budget 10000·d) and
  measures how much each option is over-represented among the top 10 % per problem cell
  (Laplace-smoothed). An option enriched ≥ 1.25× on some function keeps weight 1; any other option
  gets its median enrichment relative to the module's best option (floor 0.1) (D-F7). Run on a
  server after the Phase 6 modules are in, so that they are covered; review the proposed table
  before adopting it.
- *Done (2026-12-22), study v1:* run on the **1.0.0** space (modde 1.0.0, not the Phase 6 space):
  10 000 configurations per dimension, d = 2, 5, 10, 20, 10 instances, budget 10000·d (9.6 M runs,
  0 failures; 3 runs on f5 recorded a NaN precision: the study's running minimum propagated NaN from evaluations of overflowed points, while modde's own results and all AUCs are correct; the population had diverged under bound_correction NONE, which modde now warns about, D-F12). Its table is in
  `_priors.py`, with `mutation_base="TARGET"` set to 1 by hand. Options added in Phase 6 keep weight 1.
- Open: rerun the study on the Phase 6 space so that the new options get weights.
  Ready to run (2026-12-03): all 36 module options of the space covered; options without effect
  under `crossover="NONE"` or a non-F reference scale are inactive in the space, and the analysis
  treats the archive options as inactive with ordered donors. 580 896 runs, ≈ 385 CPU hours;
  run instructions in `dev/studies/priors/README.md`, the build is recorded in `meta.json`.
  For reuse, every configuration is also logged as an IOHprofiler data set (ioh `Analyzer`, every
  improvement at full precision; all settings, sampled and resolved, as experiment attributes).
- The pairwise interaction data serves as a cross-check only (it misses higher-order synergies).

### B4. Out of scope (with reasons in the survey report)
- Replacement schemes that break one-to-one selection: L-NTADE/L-SRTDE's "newest + top"
  populations, subset-to-subset selection, crowding.
- Unbounded populations (UDE/USHADE).
- Non-DE engines inside the algorithm (CMA-ES in EA4eig, LSHADE-SPACMA, EBOwithCMAR): modcma covers CMA-ES.
- Built-in deep-RL controllers (an interface on the ensemble credit rule instead).
- Gradient-based constraint repair (εDEag); chaotic or centre-biased initialisation.
- Late and optional: the j2020/jDE100 big/small population scheme, CoDE's three trials per target.
- Bit-reproducibility across platforms (FR-4): not in Phase 6 (D-F6).

### B5. Research output
A component-level ablation of the shortlist on CEC and BBOB, using the validated
modules: does non-linear reduction beat linear reduction; does rank pressure or
success-rate F carry L-SRTDE; do operator ensembles beat their best single arm?
The survey found no such study for most of these components.

---

## Decisions (2026-11-24)
| ID | Question | Decision |
|---|---|---|
| A-1 (D-F1) | When is `modde.legacy` removed? | Not yet. Deprecation announced now (FutureWarning, docs, changelog), no removal version; users get time to migrate |
| A-2 (D-F2) | Archive the finished phase documents? | Yes (done; `benchmarks.md` stays in `dev/` as the speed baseline) |
| A-3 (D-F3) | Track the survey report in git? | No, it stays local |
| B-1 (D-F4) | Order of the milestones | M6.1 → M6.6 as proposed, with care at M6.5 |
| B-2 (D-F4) | Target presets | `jSO`, `JADE`, `NL-SHADE-RSP`, `LSHADE-RSP` (exact, validated against the authors' code where available), `L-SRTDE-like` (approximate) |
| B-3 (D-F5) | Operator-dispatch refactor (M6.5) | Only if the standard configurations lose at most a few percent CPU time (limits as measurable on the laptop: 5 % overall, 10 % per configuration, 25 % per measurement); prototype and measure first |
| B-4 (D-F6) | Bit-reproducibility (FR-4) in Phase 6? | No, not yet |
