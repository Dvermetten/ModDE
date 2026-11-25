# Population size and restarts

The population starts with `lambda0` individuals (default $10d$). The default is
the same for every configuration: no module changes it, so a preset or your
own value sets it explicitly.

## How it works

### Constant (`NONE`, default)

$\lambda = $ `lambda0` throughout.

### Linear reduction (`LINEAR`, L-SHADE's LPSR)

After each generation, with progress $t$ (evaluations used / budget):

$$
\lambda_{\text{next}} = \operatorname{round}\big(\lambda_0 + (\lambda_{\min} - \lambda_0)\, t\big).
$$

If $\lambda_{\text{next}} < \lambda$, the worst individuals are removed (with
their own F and CR), and the archive is trimmed to its new capacity. The
schedule depends on the budget, so pass the real budget of your experiment:
with a larger budget, the population shrinks more slowly. If the run ends
earlier (target reached, `max_generations`), the population has not reached
`lambda_min` yet.

### Non-linear reduction (`NONLINEAR`, NL-SHADE-RSP)

As `LINEAR`, with

$$
\lambda_{\text{next}} = \operatorname{round}\big(\lambda_0 + (\lambda_{\min} - \lambda_0)\, t^{\,1-t}\big),
$$

which shrinks the population faster early in the run and more slowly towards the end.

`lambda_min` defaults to the smallest population the mutation can work with
(at least 4, but never more than `lambda0`): every donor needs enough distinct
random members.

### Restarts (`restarts=True`, j2020)

When the population has converged or stagnates, the next generation is replaced
by a new initial population. After each generation, a restart is triggered if

- more than `restart_equal_fraction` of the population (default 25 %, and more
  than 2 individuals) has a fitness within `restart_tol` (default $10^{-12}$) of the
  population's best, or
- the population's best has not improved for `restart_stagnation` of the budget
  (default 10 %).

At a restart, `lambda0` new individuals are sampled and evaluated with the
configured initialisation, stored F and CR and the SHADE memories return to `F0`
and `CR0`, and the archive is emptied. Every schedule (population size, the jSO
and iL-SHADE limits, the p-best schedule, weighted F) starts again on the
**remaining** budget: the progress $t$ counts from the restart. With
`restart_keep_best=True`, the best point found so far replaces the worst new
individual. The best point found is always kept (`best_x`, `best_f`), and
`opt.core.stats.restarts` counts the restarts. No restart happens when the
remaining budget cannot pay for a new population.

Set `restart_equal_fraction=1` or `restart_stagnation=1` to use only the other trigger.

## Example

```python
import numpy as np
import modde

def sphere(x):
    return float(np.sum(x ** 2))

x, f, evaluations, opt = modde.fmin(sphere, budget=10000, dim=10, lb=-5, ub=5,
                                    lambda0=180, population_reduction="LINEAR", lambda_min=4)
print(opt.lambda_)   # the final population size
```

L-SHADE with non-linear reduction and restarts:

```python
x, f, evaluations, opt = modde.fmin(sphere, budget=20000, dim=10, lb=-5, ub=5, preset="L-SHADE",
                                    population_reduction="NONLINEAR", restarts=True)
print(opt.core.stats.restarts)
```

## Options and parameters

<!-- modde:params population_size -->

## Interactions

<!-- modde:interactions population_size -->

## Changes from 0.0.4

- The default population size no longer changes to $18d$ when population reduction is on; set `lambda0` yourself (the `L-SHADE` preset does).
- The initial population counts towards the budget, so the schedule ends exactly at the budget.
- `lambda_min` is a parameter.
