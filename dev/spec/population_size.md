# Population size and restarts

Parameters: `lambda0`, `population_reduction`, `lambda_min`, `restarts`,
`restart_tol`, `restart_equal_fraction`, `restart_stagnation`, `restart_keep_best`.

- `lambda0` is the initial size. Its default (10·d) is the same for every configuration; no module changes it (D-D6, KI-31).
- `lambda_min` (default `min(lambda0, max(4, n_parents_needed + 1))`, DERIVED) is the final size of a reduction schedule. Resolution guarantees `n_parents_needed + 1 ≤ lambda_min ≤ lambda0` (D-D5).

## Progress
Every schedule (population size, jSO/iL-SHADE caps, p-best schedule, weighted F,
`pbest_exclude_target`) uses the progress

`t = min(1, (E − E₀) / (budget − E₀))`,

with `E` the evaluations counted by the problem and `E₀` the evaluation count at the
start of the current restart (0 without restarts, so `t = E / budget`). A restart thus
runs every schedule again on the remaining budget (Phase 6).

## NONE
`λ = lambda0` throughout (until a restart, which also starts from `lambda0`).

## LINEAR (L-SHADE's LPSR)
At the end of `adapt()`, after the archive and memory updates, with progress
`t` after this generation's evaluations:

`λ_next = round(lambda0 + (lambda_min − lambda0) · t)`

## NONLINEAR (NL-SHADE-RSP, Phase 6)
As LINEAR, with

`λ_next = round(lambda0 + (lambda_min − lambda0) · t^(1−t))`

(the population shrinks faster early in the run). From the NL-SHADE-RSP code (CEC 2021):
`round((NIndsMin − NIndsMax)·pow(t, 1 − t) + NIndsMax)`.

## Removal (LINEAR and NONLINEAR)
If `λ_next < λ`: remove the `λ − λ_next` individuals with the **highest** `f`
(ties: the higher index is removed first), together with their stored
`F_i, CR_i`. Then trim the archive to its new capacity (selection_archive.md §3).
`λ` never increases, except at a restart.

Since `E` includes the initial population and any evaluations the problem had
before the run (D-B3), `t` measures progress on the problem's total budget.
The schedule is tied to the budget: if the run ends earlier (target reached,
`max_generations`), λ has not reached `lambda_min` yet.

## Restarts (`restarts`, Phase 6; j2020)
**Trigger**, checked at the end of `adapt()` (after the population size update), with
`f_best = min f_i` of the current population. A restart is triggered if either holds:
1. **Equal fitness:** more than `restart_equal_fraction · λ` individuals, and more than 2,
   have `|f_i − f_best| < restart_tol` (j2020: fraction 0.25, tolerance 1e-12).
2. **Stagnation:** the population's best value has not improved for more than
   `restart_stagnation · budget` evaluations (j2020: `MaxFES/10`, i.e. 0.1). The count
   starts at the (re)initialisation; any decrease of `min f_i` (selection or an oppositional
   jump) resets it.

No restart is triggered if the remaining budget is smaller than the number of initial
candidates (`ceil(lambda0·(1 + oversampling_factor))`); the run then continues normally.
Setting `restart_equal_fraction = 1` (or `restart_stagnation ≥ 1`) switches a trigger off.

**Response** (the next generation is replaced by a new initialisation):
- `E₀ ← E`; sample and evaluate new initial candidates with the configured initialisation
  (sampler, (quasi-)opposition, oversampling; initialization.md), keep the best `lambda0`.
  A user-given `initial_population` is used only for the first initialisation.
- `λ ← lambda0`; stored `F_i, CR_i ← F0, CR0`; SHADE memories `← F0, CR0`, write index `k ← 0`;
  archive emptied.
- `restart_keep_best`: the best point found so far (over all restarts) replaces the worst new
  individual (with its fitness; not evaluated again).
- The best-so-far (`best_x`, `best_f`) and all counters are kept; `restarts` counts restarts.

In ask-tell mode the new candidates are the next `ask()` batch. The restart costs the
evaluations of the new initial population and nothing else.

## Random draws
Population size: none (archive trimming draws are specified in selection_archive.md).
Restarts: those of the initialisation (initialization.md).
