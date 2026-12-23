# Changelog

## 1.1.0 (2026-12-23)

**New modules** (all off by default; 1.0 results are unchanged)

- Generalised success-history memory: `memory_weights` (fitness `IMPROVEMENT`,
  trial-parent `DISTANCE` as in DISH, or `EQUAL` weights as in JADE),
  `memory_learning_rate` (smoothing of the memory update: 1 replaces, 0.5
  averages as in iL-SHADE and jSO, 0.1 is JADE), `memory_fixed_slot` (a slot
  that gives F = CR = 0.9: the last of the memory as in jSO, or an extra one as
  in LSHADE-RSP), `memory_CR_record` (learn the sampled CR or the fraction of
  coordinates actually taken from the donor, as in L-SRTDE), `memory_terminal_CR` (L-SHADE's terminal CR value as
  in the paper or as in the original codes) and `shade_F_redraw` (redraw a
  non-positive F from a new slot or from the same slot, as the original codes do).
- p-best: `pbest_sampling="LINEAR"` with `pbest_rate_end` (a linear schedule for
  p, e.g. jSO's 0.25 → 0.125), and `pbest_exclude_until` (the fraction of the
  budget during which p-best differs from the target: 0.5 in iL-SHADE and jSO,
  1 in NL-SHADE-RSP; 0, the default, never). `pbest_sampling="SUCCESS_RATE"`
  (L-SRTDE) shrinks the p-best pool when many trials succeed.
- Rank-based selection of the difference-vector members (`donor_selection`:
  `LINEAR_RANK` as in LSHADE-RSP, `EXP_RANK` with `donor_selection_pressure` as in L-SRTDE
  and NL-SHADE-RSP; `donor_selection_roles` picks r1, r2 or both).
- `adaptation_method_F="SUCCESS_RATE"`: L-SRTDE's F, which follows the share of
  successful trials in the last generation (`stats.success_rate`).
- `parameter_caps="ILSHADE"`: iL-SHADE's limits on F and CR by budget progress
  (`parameter_caps` replaces `use_jso_caps`, see below).
- Crossover: `crossover="BIN_EXP"` chooses binomial or exponential crossover
  per generation (`crossover_exp_prob`), optionally with NL-SHADE-RSP's binomial
  CR ramp (`crossover_bin_CR="RAMP"`); `crossover_exp_wrap=False` stops the
  exponential block at the last coordinate. Eigenvector crossover can be used in
  part of the generations (`eigen_crossover_prob`) and can learn its basis from
  the best individuals or from those nearest to the best
  (`eigen_crossover_subset`, `eigen_crossover_subset_size`), as in CoBiDE and
  LSHADE-cnEpSin.
- `CR_sorting`: the CRs of a generation go to the individuals by fitness, the
  smallest to the best (NL-SHADE-RSP, NL-SHADE-LBC).
- `population_reduction="NONLINEAR"`: NL-SHADE-RSP's population size schedule,
  which shrinks faster early in the run.
- Restarts (`restarts`, as in j2020): a new initial population when the
  population has converged (`restart_tol`, `restart_equal_fraction`) or stagnates
  (`restart_stagnation`); every schedule then runs again on the remaining budget.
  `restart_keep_best` carries the best point over.
- Operator ensembles (`ensemble`, **experimental**: the interface may change
  without a deprecation period, and no preset validates it yet): several
  operator configurations ("arms") in
  one population, each individual assigned an arm per generation
  (`ensemble_assignment`: `ROULETTE`, `SUS`, `SHARES`), with the arms' shares
  credited from their results (`ensemble_credit`: SaDE's `SUCCESS_RATE`, IMODE's
  `IMPROVEMENT`, MPEDE's `REWARD`, or `NONE`). Arms have their own F/CR control
  and memory, or share the run's (`ensemble_shared_FCR`). See
  [Operator ensemble](modules/ensemble.md).
- DE/current-to-rand/1: `crossover="NONE"` uses the donor as the trial, and
  `mutation_reference_scale` scales the '-to-X' term by a uniform random K per
  individual (`UNIFORM`, as in CoDE and MPEDE) or per coordinate
  (`UNIFORM_PER_COORDINATE`, as in EPSDE) instead of F.
- `mutation_ordered_donors`: the '-to-X' member and the first difference pair
  are sorted by fitness, so the difference points from worse to better
  (current-to-ord_pbest, as in EBSHADE and mLSHADE-RL).
- `archive_selection="ADAPTIVE"`: NL-SHADE-RSP's adaptive probability of taking
  x_r2 from the archive (`archive_prob`), which follows the improvements of
  trials with and without an archive member.
- `memory_code_rules="NL_SHADE_RSP"`: the memory update of NL-SHADE-RSP's code
  (no terminal CR value, a reset to 0.5 after a generation without successes,
  and, with SHADE F, the last F drawn recorded for every success: a quirk of
  that code).

**New presets**

- `jSO` and `iL-SHADE`, built from the authors' competition code, and `JADE`
  (from the paper). `DISH` is jSO with distance-based weights (an
  approximation: the paper's description and jSO's code differ in details).
  `jSO` and `iL-SHADE` reproduce the authors' published CEC runs (see
  [Validation](validation.md)).
- `LSHADE-RSP` (from the authors' CEC 2018 code, which it reproduces) and `L-SRTDE-like` (L-SRTDE's
  adaptive components on a single population with one-to-one selection; an
  approximation).
- `NL-SHADE-RSP` (CEC 2021 winner), from the authors' code, which it reproduces
  (see [Validation](validation.md)).
- Presets say what they follow: the paper, the authors' code, or an approximation
  ([Presets](presets.md), with a short guide to choosing a configuration). The
  `L-SHADE` notes give the three settings that reproduce the authors' code.

**Configuration space**

- `get_configspace(dim, priors=...)`: opt-in sampling weights for the module
  options (`True` for modde's table, or your own mapping). modde's table comes
  from a study of 10 000 uniform configurations per dimension on BBOB: options
  that are never clearly needed and typically worse get a lower weight (e.g.
  fixed F 0.55, no archive 0.81); options needed on some function keep weight 1.
- `memory_size` is tuned in [1, max(100, 20d)] (NL-SHADE-RSP uses 20d slots).
- Options without effect are no longer sampled: with `crossover="NONE"` the CR
  control, `CR0` and `eigen_crossover` are inactive; `mutation_use_weighted_F`
  is active only when the '-to-X' term is scaled by F; `F0` is inactive with
  `adaptation_method_F="SUCCESS_RATE"`; `memory_fixed_slot` needs SHADE F or
  SHADE/LSHADE CR. `mutation_ordered_donors` is offered only without an archive
  (it draws all its members from the population, so an archive would be kept but
  never used).
- `get_presets(dim, cs)` and `write_irace_files` leave out, with a warning,
  presets that a restricted space (e.g. `simplified=True`) cannot represent,
  instead of silently dropping their settings.
- The irace files can be read by irace 4: conditions use `|` and `&`, and the
  parameter file says which `digits` setting irace needs (`restart_tol` goes
  down to 1e-12).
- The source of the priors is recorded in the space (`cs.meta["modde_priors"]`).
- `config_from_settings` warns about settings the configuration cannot reproduce
  (for example an ensemble).

**Easier to use**

- `get_configspace(dim, simplified=True)`: a configuration space with only the main
  modules (mutation, archive, crossover, bound correction, F/CR control, population
  size reduction, restarts) and their main numbers, 15 hyperparameters instead of
  65. Every other setting keeps its default.
- Every module and setting has a short description (two or three lines, plain
  text) for tools that show them to users: `modde.module_info()`,
  `modde.setting_info()`, and in the configuration space itself (`hp.meta["info"]`
  and `hp.meta["module"]` for each hyperparameter, `cs.meta["modde_modules"]` for
  the modules; ConfigSpace's JSON format keeps the hyperparameters' `meta`, not the
  space's).
- `opt.describe()` lists the settings a run uses, grouped by module, each with
  where its value came from (set by you, the preset, a default, or derived), and
  what each ensemble arm changes.
- `settings_dict(active_only=True)` leaves out settings without effect;
  `settings_dict(user_only=True)` no longer lists `track_evaluations` when it was
  not set.
- The "has no effect" warnings name the rule and the current value, for module
  options and numeric values alike ("pbest_rate has no effect: it is used only
  when pbest_sampling = FIXED or LINEAR (here: RANDOM)"). They come from the same
  rules as the configuration space; `CR0` with `crossover="NONE"` now warns too.
- `Settings` and `Modules` have readable reprs, module options can be read from
  the settings directly (`opt.settings.mutation_base`), and `dir(opt)` lists the
  optimizer state.
- `restarts`, `success_rate` and `archive_prob` can be watched by an ioh logger.
- `adaptation_method_F="LSHADE"` is accepted (L-SHADE adapts F as SHADE does).
- `fmin`'s budget defaults to `10000 * dim`, as for `ModularDE` and `AskTellDE`.
- Settings that only reproduce a detail of an authors' code (`shade_F_redraw`,
  `memory_terminal_CR`, `memory_code_rules`,
  `crossover_exp_wrap`, `archive_content`) are marked as *code details* in the
  docs and collected under "Reproducing the original code" on the module pages.
- The docs have a state reference (every attribute of a run), a p-best overview
  (which parameters each mode uses), and say which options the interaction study
  covers (those of 1.0).

**Changed**

- `AskTellDE` no longer forwards the core's methods (`run()` evaluated outside
  ask and tell); its state can be read but not assigned.
- A seed drawn by modde (none given) is now below 2^53, so it is exact as a
  float: the seed in an ioh log (`log_to`) or a JSON file reproduces the run.
  `log_to` warns about a larger seed of your own.

**Deprecated** (still working, with a `FutureWarning`; to be removed in 2.0)

- `eigenvalue_crossover` is now `eigen_crossover` (it is eigenvector crossover).
- `use_jso_caps=True` is now `parameter_caps="JSO"`; `parameter_caps` also
  offers iL-SHADE's limits, which could not be combined with jSO's anyway.
- The presets `JADE-like` and `jSO-like` (use `JADE` and `jSO`). They are no
  longer listed by `preset_names()` and `get_presets()`.
- `modde.legacy`, the 0.0.4 implementation, will be removed in a future
  release (no date yet). Importing it now raises a `FutureWarning`, which is
  shown by default, instead of a `DeprecationWarning`. Move to the new API (see
  [Migrating from 0.0.4](migration.md)), or pin `modde==0.0.4` to keep the old
  implementation.

**Statistics and logging**

- `track=[...]` on `ModularDE`, `AskTellDE` and `fmin` chooses statistics to
  record once per generation in `opt.history`: names from
  `modde.statistic_info()` or your own functions `f(opt)`. `history` always
  holds `generation`, `evaluations` and `best_f`; `opt.record()` adds a row
  when you run the single steps yourself (FR-1).
- New statistics, also readable as attributes: `archive_size`, `diversity`
  (population spread relative to the bounds), `F_mean`, `CR_mean` and
  `CR_memory_mean`.
- `log_to="folder"` on `ModularDE` and `fmin` writes the run for IOHanalyzer:
  every resolved setting as an experiment attribute, the seed as a run
  attribute and the tracked statistics next to the objective values. An ioh
  logger of your own can be passed instead (FR-7).

**Performance** (results unchanged: identical best points, evaluations and histories)

- Classic DE, L-SHADE and jSO run about 8–17% faster per evaluation (d = 10 and
  100), mainly because bound correction tests the bounds before dividing and
  computes its statistics (`CS`, `ED`) without temporary vectors.
- Ensemble arms with the same eigen crossover settings share the eigenbasis of a
  generation: an ensemble of three eigen-crossover arms runs about twice as fast.
- Fewer copies per generation: the trials of the crossover, and the batch passed
  to a vectorised objective (handed to numpy instead of copied).
- Less Python work per generation: statistics are read without wrapper
  functions, and `diversity` and `CR_memory_mean` no longer copy the settings.

**Platforms**

- Wheels for Linux aarch64 (manylinux_2_28), built natively on GitHub's arm64
  runners; CI also tests on Linux aarch64.

**Fixed**

- A population that diverges far beyond the bounds (possible only with
  `bound_correction="NONE"`, e.g. on BBOB f5) now gives a one-time
  `RuntimeWarning` well before its coordinates overflow to inf or NaN; the run
  itself is unchanged. With `bound_correction="NONE"`,
  `opt.core.stats.max_offset` gives the distance from the centre of the bounds
  in box widths.

- `modde.legacy` works on Python 3.14: its parameter classes read their fields
  from the class annotations, which Python 3.14 no longer stores in the class
  body, so every legacy constructor failed. CI now tests Python 3.11, 3.13 and
  3.14.

## 1.0.0 (2026-12-02)

A rewrite of modde with a C++ core. See [Migrating from 0.0.4](migration.md).

**Core**

- The algorithm runs in C++17 (Eigen, nanobind bindings): 15–33× faster than
  0.0.4 for L-SHADE, 1.5–3× for classic DE (whose runtime is dominated by the
  objective function).
- Settings are resolved once: defaults are filled in, values are validated, and
  each value records where it came from (user, problem, default, derived). A
  value you set is never changed; conflicts are errors and settings without
  effect give warnings.
- Exact budget: the problem counts evaluations, including the initial
  population, and the budget is never exceeded.
- Seeded runs are reproducible with the same build on the same machine.
- Robust to awkward objective values: NaN counts as +inf (with a warning), and
  infinite values (penalties) do not disturb parameter adaptation.
- The run stops right after the batch that reaches the target, including an ioh
  problem's own target.

**Modules**

- Every module follows its paper; all bugs and deviations of 0.0.4 are fixed
  (listed in the migration guide).
- New: L-SHADE CR adaptation (`adaptation_method_CR="LSHADE"`, Lehmer mean and
  terminal value), quasi-oppositional initialisation, `archive_content`
  (archive the replaced parents or the successful trials), modde's own Sobol and
  Halton samplers.
- Constants that were hard-coded are parameters (`hvb_alpha`, SHADE scales,
  jDE rates and ranges, `lambda_min`, `pbest_rate`, ...).

**Interface**

- `modde.fmin` and `modde.ModularDE` for plain functions and ioh problems; plain
  functions are wrapped as ioh problems, so ioh logging works for them too,
  including modde's internal state (per evaluation with `track_evaluations=True`).
- Named presets (`preset="L-SHADE"`): DE variants, jDE, ODE, SHADE, L-SHADE,
  and approximations of JADE and jSO.
- Configuration space for tuning (`modde.get_configspace`), with conversion
  between configurations and settings, and an irace exporter.
- Ask-tell interface (`modde.AskTellDE`), following exactly the same trajectory
  as `run()` for the same seed.
- The full state (population, donors, trials, archive, memories) is readable and,
  between steps, writable (with shape checks); a generation can be run step by step.
- Maximisation problems: all values (`best_f`, `fitness`, `target`,
  `initial_fitness`) are in the problem's own sign.
- Clear errors: unknown settings (with hints for 0.0.4 names), wrong types,
  conflicting arguments (`settings` together with other settings, `preset`
  together with `config`); warnings for settings that have no effect.
- `opt.settings_dict(user_only=True)` gives the settings that reproduce a run.

**Documentation and validation**

- Documentation site with tutorials, a module reference, the parameter
  reference and the results of the module interaction study.
- Validated against independent implementations of DE, jDE, SHADE and L-SHADE,
  and against the published CEC 2014 results of L-SHADE (see [Validation](validation.md)).

**Removed**

- The 0.0.4 implementation is kept as `modde.legacy` (deprecated); the top-level
  names now refer to the new API.

## 0.0.4

Pure-Python implementation, available as `modde.legacy`.
