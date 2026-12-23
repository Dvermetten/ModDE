# Operator ensemble

!!! warning "Experimental"
    The ensemble is new in 1.1 and experimental: its settings may change in a minor
    release without a deprecation period, and no preset validates it against published
    results yet.

An ensemble runs several operator configurations ("arms") side by side in one
population. Every generation, each individual is assigned an arm. Its donor, trial
and (optionally) F and CR come from that arm's settings. After selection, the arms
are credited from their results, and the credit sets how many individuals each arm
gets in the next generation. This is the common core of SaDE, MPEDE and IMODE.

Without `ensemble` (the default) every individual uses the run's settings, exactly as
before.

## How it works

**Arms.** `ensemble` is a list of at least two dicts. Each dict holds the settings in
which an arm differs from the run, and the arm inherits everything else. An arm may
change:

- mutation: `mutation_base`, `mutation_reference`, `mutation_n_comps`, the p-best and
  donor-selection options, `mutation_use_weighted_F`, `use_archive`;
- crossover: `crossover` and its options, `eigen_crossover` and its options;
- F and CR control: `adaptation_method_F`, `adaptation_method_CR`, the memory options,
  `CR_sorting`, the caps, `F0`, `CR0`, `memory_size` and the other F/CR parameters.
  An arm cannot change these when `ensemble_shared_FCR=True`.

Everything else belongs to the whole run, and setting it in an arm is an error.
This includes initialisation, population size and restarts, bound correction, the
archive's capacity and content, and the ensemble settings. All arms share the
population, the archive and the bound correction. Donors and the p-best pool are
drawn from the whole population. The archive is kept if any arm uses it.

**F and CR.** By default each arm has its own F/CR control and its own memory, which
learns only from that arm's successes (SaDE, MPEDE). With `ensemble_shared_FCR=True`,
the run's F/CR control and memory serve all individuals (IMODE). An arm without F
(CR) adaptation uses its own `F0` (`CR0`).

**Assignment** (`ensemble_assignment`), at the start of each generation:

| Option | Rule | From |
|---|---|---|
| `ROULETTE` (default) | each individual draws its arm with the arms' probabilities | IMODE |
| `SUS` | stochastic universal sampling ($\lambda$ evenly spaced pointers), then a random permutation | SaDE |
| `SHARES` | group sizes proportional to the shares (largest remainder), random members | MPEDE |

**Credit** (`ensemble_credit`), after selection, from the arm's evaluated trials.
$w$ is `ensemble_window` and $\varepsilon$ is `ensemble_floor`; their defaults
depend on the rule and come from the authors' code:

| Option | Shares | $w$, $\varepsilon$ |
|---|---|---|
| `SUCCESS_RATE` (default, SaDE) | equal for the first $w$ generations, then $p_k \propto n^{s}_k / (n^{s}_k + n^{f}_k) + \varepsilon$ over the last $w$ generations (selected / all trials) | 50, 0.01 |
| `IMPROVEMENT` (IMODE) | $S_k$ = mean of $\max(0, \Delta f) / \lvert f_\text{parent} \rvert$ over the arm's trials; $p_k = \operatorname{clip}(S_k / \sum S, \varepsilon, 1 - \varepsilon)$; equal shares whenever an arm did not improve | 1, 0.1 |
| `REWARD` (MPEDE) | every arm keeps a share $\varepsilon$; the arm with the largest improvement per trial over the last $w$ generations gets the rest | 20, 0.2 |
| `NONE` | equal, fixed shares (an ensemble without adaptation, for comparisons) | – |

A restart resets the shares and the memories.

## Example

A SaDE-like pool of four arms, each with its own CR memory:

```python
import numpy as np
import modde

def rastrigin(x):
    return float(10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))

arms = [
    {"mutation_base": "RAND"},                                  # rand/1/bin
    {"mutation_base": "TARGET", "mutation_reference": "BEST",
     "mutation_n_comps": 2},                                    # current-to-best/2/bin
    {"mutation_base": "RAND", "mutation_n_comps": 2},           # rand/2/bin
    {"mutation_base": "TARGET", "mutation_reference": "PBEST",
     "use_archive": True},                                      # current-to-pbest/1 with archive
]
opt = modde.ModularDE(rastrigin, dim=10, lb=-5, ub=5, budget=50_000, seed=1,
                      ensemble=arms, ensemble_credit="SUCCESS_RATE",
                      adaptation_method_CR="SHADE")
opt.run()
print(opt.best_f, opt.arm_shares)
```

`opt.arm_of` gives each individual's arm in the current generation,
`opt.arm_shares` the shares for the next assignment, and
`opt.arm_memories` the arms' memories. `opt.describe()` lists what each arm changes.

The ensemble is not part of the ConfigSpace: a space over lists of arms would need a
fixed number of arm slots with conditional settings in each.

## What the published algorithms need beyond this

The ensemble reproduces the assignment and credit rules of SaDE, MPEDE and IMODE. The
published algorithms also use operators and parameter rules that modde does not have,
so none of them is a preset:

- SaDE: F ~ N(0.5, 0.3) without truncation, a CR median memory per arm, and
  current-to-rand/1 without crossover;
- MPEDE: current-to-rand/1 without crossover, and copying the best individual into
  every group;
- IMODE: its third operator $F x_{r_1} + F (x_\varphi - x_{r_3})$, its memory
  rules, a population of $6d^2$, and SQP local search.

## Options and parameters

<!-- modde:params ensemble -->
