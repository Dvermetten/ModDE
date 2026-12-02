# Operator ensemble (Phase 6, M6.5)

Parameters: `ensemble`, `ensemble_assignment`, `ensemble_credit`, `ensemble_shared_FCR`,
`ensemble_window`, `ensemble_floor`. Sources: the authors' code of SaDE, MPEDE and IMODE
(KI-56); the common abstraction is from the Phase 6 survey (arms + assignment + credit).

## 1. Arms
`ensemble` is a list of `K ≥ 2` arms. Each arm is a dict of the settings in which its operators
differ from the run's; everything else it inherits from the run:

| An arm may set | |
|---|---|
| mutation | `mutation_base`, `mutation_reference`, `mutation_n_comps`, `pbest_sampling`, `pbest_exclude_target`, `donor_selection`, `donor_selection_roles`, `mutation_use_weighted_F`, `use_archive`, `pbest_rate`, `pbest_rate_max`, `pbest_rate_end`, `pbest_rate_sr`, `pbest_rate_decay`, `rank_pressure` |
| crossover | `crossover`, `crossover_bin_CR`, `crossover_exp_wrap`, `eigenvalue_crossover`, `eigen_crossover_subset`, `crossover_exp_prob`, `eigen_crossover_prob`, `eigen_crossover_subset_size` |
| F/CR control (not with `ensemble_shared_FCR`) | `adaptation_method_F`, `adaptation_method_CR`, `shade_F_redraw`, `memory_weights`, `memory_fixed_slot`, `memory_CR_record`, `memory_terminal_CR`, `CR_sorting`, `use_jso_caps`, `use_ilshade_caps`, `F0`, `CR0`, `memory_size`, `shade_scale_F`, `shade_scale_CR`, `memory_learning_rate`, `jde_*` |

Everything else (problem, initialisation, population size and restarts, bound correction,
archive capacity and content, oppositional generation, the ensemble settings) belongs to the
whole run; setting it in an arm is an error. The archive is kept if the run or any arm uses it;
an arm's `use_archive` decides whether its mutation draws from it.

All arms share the population, the archive, the random stream and the bound correction. Donors,
the best and the p-best pool are drawn from the whole population, whatever their arm.

**F/CR control.** With `ensemble_shared_FCR = False` (default; SaDE, MPEDE) each arm samples F/CR
with its own settings and has its own memory, which learns only from its own successes. With
`True` (IMODE) the run's F/CR control and memory serve everyone, as without an ensemble.
`CR_sorting` and the caps act within an arm (on all individuals when shared). An arm without
F (CR) adaptation uses its `F0` (`CR0`) for every individual; jDE values belong to the individual
(they are kept with it when it changes arm) and start from the run's `F0`, `CR0`.

## 2. One generation
1. **Assignment** (`ensemble_assignment`), before sampling F/CR, from the shares `s_k` (§3):
   - `ROULETTE` (IMODE, mLSHADE-RL code): every individual draws its arm with probability
     `s_k / Σ s`.
   - `SUS` (SaDE code): stochastic universal sampling with `λ` equally spaced pointers
     (one offset `~ U(0, 1/λ)`), then the labels are assigned by a random permutation.
   - `SHARES` (MPEDE code): group sizes `n_k` proportional to `s_k` (largest remainder, ties to
     the lower arm, `Σ n_k = λ`); a random permutation decides the members.
2. Sampling F/CR, mutation and crossover run once per arm on that arm's individuals, in arm
   order (one scope per arm; F/CR once for everyone when shared). Per-generation decisions of an
   operator (exponential or binomial, eigenbasis or not) are drawn per arm.
3. Bound correction, evaluation and one-to-one selection as without an ensemble.
4. **Credit** (`ensemble_credit`) from this generation's evaluated trials, per arm: trials,
   selected trials (ties included), the sum of relative improvements `max(0, Δf) / |f_parent|`
   (0 if `f_parent = 0`) and the sum of absolute improvements `Δf` (strict improvements with a
   finite `Δf` only).
5. Memory updates (per arm or shared), then archive, population size, restarts.

## 3. Credit rules
`w = ensemble_window`, `ε = ensemble_floor`; defaults depend on the rule (the authors' code).

- `SUCCESS_RATE` (SaDE; `w = 50`, `ε = 0.01`): equal shares until `w` generations have passed;
  then `s_k ∝ ns_k / (ns_k + nf_k) + ε` over the last `w` generations, where `ns` counts
  selected trials and `ns + nf` all trials of the arm (`ε` alone without trials).
- `IMPROVEMENT` (IMODE; `w = 1`, `ε = 0.1`): `S_k` = summed relative improvement / trials of the
  arm over the last `w` generations; if every `S_k > 0`, `s_k = clip(S_k / Σ S, ε, 1 − ε)`
  (not renormalised before the clip; the assignment normalises), else equal shares. The reset to
  equal shares whenever one arm has no improvement is the code's rule (`count_S ~= 0` holds only
  if all arms improved).
- `REWARD` (MPEDE; `w = 20`, `ε = 0.2`): every arm keeps a share `ε` (its indicator group), the
  leading arm gets the rest `1 − K ε`. Every `w` generations the leader becomes the arm with the
  largest `Σ Δf / Σ trials` since the last decision (ties: uniformly at random); the sums then
  restart from 0.1 and 1 (the code's values). The first arm leads at the start. Requires
  `K ε ≤ 1`.
- `NONE`: equal, fixed shares (for ablations: an ensemble without adaptation).

A restart (population_size.md) resets the shares, histories and memories.

## 4. Not reproduced (the published algorithms need more than the ensemble)
- **SaDE:** F ~ N(0.5, 0.3) without truncation; CR from the median of the arm's successful CRs
  over the learning period; the arms rand-to-best/2 (based on `x_i`) and current-to-rand/1
  without crossover with one `K ~ U(0,1)` per generation; parents not distinct from `i`.
- **EPSDE:** discrete F/CR pools and per-individual (strategy, F, CR) triples (the code reassigns
  every generation and copies stored successes with probability = recent failure rate).
- **MPEDE:** JADE memories per arm are available (`memory_weights = EQUAL`,
  `memory_learning_rate = 0.1`), but not current-to-rand/1 without crossover, nor the elitist
  injection of the global best into every group.
- **IMODE:** the third operator `F·x_r1 + F·(x_φ − x_r3)`, the memory start 0.2 and slot reset
  to 0.5 without successes, the population `6·D² → 4`, SQP local search, random bound handling.
- mLSHADE-RL divides the improvement by `|f_child|`; modde uses `|f_parent|` (IMODE).

## 5. Implementation notes
- Without `ensemble` the operators run once on all individuals with the run's settings, exactly
  as in 1.0 (same random stream); the CPU check of M6.0 compares this path.
- `crossover_was_exp` / `crossover_was_eigen` report the last arm's decision.
- `arm_of`, `arm_shares` and `arm_memories` expose the state.
