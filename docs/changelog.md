# Changelog

## Unreleased

**New modules** (all off by default; 1.0 results are unchanged)

- Generalised success-history memory: `memory_weights` (fitness `IMPROVEMENT`,
  trial-parent `DISTANCE` as in DISH, or `EQUAL` weights as in JADE),
  `memory_learning_rate` (smoothing of the memory update: 1 replaces, 0.5
  averages as in iL-SHADE and jSO, 0.1 is JADE), `memory_fixed_slot` (the last
  slot gives F = CR = 0.9), `memory_terminal_CR` (L-SHADE's terminal CR value as
  in the paper or as in the original codes) and `shade_F_redraw` (redraw a
  non-positive F from a new slot or from the same slot, as the original codes do).
- p-best: `pbest_sampling="LINEAR"` with `pbest_rate_end` (a linear schedule for
  p, e.g. jSO's 0.25 → 0.125), and `pbest_exclude_target` (p-best differs from
  the target in the first half of the budget).
- `use_ilshade_caps`: iL-SHADE's limits on F and CR by budget progress.
- `population_reduction="NONLINEAR"`: NL-SHADE-RSP's population size schedule,
  which shrinks faster early in the run.
- Restarts (`restarts`, as in j2020): a new initial population when the
  population has converged (`restart_tol`, `restart_equal_fraction`) or stagnates
  (`restart_stagnation`); every schedule then runs again on the remaining budget.
  `restart_keep_best` carries the best point over.

**New presets**

- `jSO` and `iL-SHADE`, built from the authors' competition code, and `JADE`
  (from the paper). `DISH` is jSO with distance-based weights (an
  approximation: the paper's description and jSO's code differ in details).
  `jSO` and `iL-SHADE` reproduce the authors' published CEC runs (see
  [Validation](validation.md)).
- `JADE-like` and `jSO-like` are superseded by `JADE` and `jSO` and kept for
  compatibility.

**Deprecated**

- `modde.legacy`, the 0.0.4 implementation, will be removed in a future
  release (no date yet). Importing it now raises a `FutureWarning`, which is
  shown by default, instead of a `DeprecationWarning`. Move to the new API (see
  [Migrating from 0.0.4](migration.md)), or pin `modde==0.0.4` to keep the old
  implementation.

## 1.0.0 (unreleased)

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
