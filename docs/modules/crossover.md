# Crossover

Crossover mixes the donor $v_i$ with the target $x_i$ into the **trial vector**
$u_i$. The crossover rate $CR_i$ controls how much comes from the donor.

## How it works

### Binomial (`BIN`, default)

Each coordinate comes from the donor with probability $CR_i$; one random
coordinate $j_{\text{rand}}$ always does:

$$
u_{ij} = \begin{cases} v_{ij} & \text{if } \rho_{ij} \le CR_i \text{ or } j = j_{\text{rand}},\\ x_{ij} & \text{otherwise,}\end{cases}
\qquad \rho_{ij} \sim U(0, 1).
$$

### Exponential (`EXP`)

A block of $L$ cyclically consecutive coordinates, starting at a random
position, comes from the donor. $L$ starts at 1 and grows while
$\rho < CR_i$, so $P(L \ge l) = CR_i^{\,l-1}$ (at most $d$).

Exponential crossover wraps around from the last coordinate to the first. With
`crossover_exp_wrap=False` (the NL-SHADE-RSP code) the block stops at the last
coordinate, so blocks that start late are short.

### Binomial or exponential per generation (`BIN_EXP`)

Each generation, the whole population uses exponential crossover with
probability `crossover_exp_prob` (default 0.5) and binomial crossover otherwise,
as in NL-SHADE-RSP. With `crossover_bin_CR="RAMP"`, the binomial generations
ignore $CR_i$ and use

$$
CR_b = \max(0,\ 2t - 1),
$$

with $t$ the fraction of the budget used: in the first half, binomial
generations change only the single coordinate $j_{\text{rand}}$; then $CR_b$
rises linearly to 1. The exponential generations use $CR_i$, and the memory
learns $CR_i$ in both cases (NL-SHADE-RSP's code does the same).

### No crossover (`NONE`)

`crossover="NONE"` uses the donor itself as the trial, $u_i = v_i$. Together
with a uniform scale on the '-to-X' term (`mutation_reference_scale`, see
[Mutation](mutation.md)) this gives DE/current-to-rand/1 as in CoDE, MPEDE and
EPSDE, which is rotation invariant. CR and eigenvector crossover are not used,
so a CR control or `eigen_crossover` set together with `NONE` gives a
warning and is inactive in the configuration space. In an
[ensemble](ensemble.md), a CR control shared with arms that do use crossover
is fine.

### Eigenvector crossover (`eigen_crossover`)

Crossover happens in the eigenbasis of the population covariance, which makes
it rotation-invariant. With $C = \operatorname{cov}(X) = B \Lambda B^\top$:

1. express target and donor in the eigenbasis: $x'_i = B^\top x_i$, $v'_i = B^\top v_i$;
2. apply binomial or exponential crossover to $x'_i, v'_i$;
3. rotate back: $u_i = B u'_i$.

With $\lambda \le d$ the covariance is singular; the decomposition still works.
The eigenvectors are ordered by increasing eigenvalue, which decides which
coordinates are "consecutive" for exponential crossover.

CoBiDE and LSHADE-cnEpSin use the eigenbasis only part of the time, and learn it
from part of the population:

- `eigen_crossover_prob` (default 1): each generation uses the eigenbasis with
  this probability, otherwise the normal coordinates (both algorithms: 0.4);
- `eigen_crossover_subset`: the covariance comes from `ALL` individuals
  (default), the `BEST` ones by $f$ (CoBiDE), or the ones `NEAREST_BEST` to the
  best individual in Euclidean distance (LSHADE-cnEpSin). The subset has
  $\max(2, \operatorname{round}(s\lambda))$ members, with
  $s = $ `eigen_crossover_subset_size` (default 0.5, as in both algorithms).

With $d = 1$, both binomial and exponential crossover always take the donor
coordinate, so CR (and its adaptation) has no effect.

## Example

```python
import numpy as np
import modde

def ellipsoid(x):
    return float(np.sum(10 ** (6 * np.arange(len(x)) / (len(x) - 1)) * x ** 2))

x, f, *_ = modde.fmin(ellipsoid, budget=5000, dim=10, lb=-5, ub=5, eigen_crossover=True)
```

CoBiDE-style eigen crossover (the eigenbasis of the best half, in 40 % of the
generations):

```python
x, f, *_ = modde.fmin(ellipsoid, budget=5000, dim=10, lb=-5, ub=5, eigen_crossover=True,
                      eigen_crossover_prob=0.4, eigen_crossover_subset="BEST")
```

## Options and parameters

<!-- modde:params crossover -->

## Interactions

<!-- modde:interactions crossover -->

## Changes from 0.0.4

- Eigenvector crossover rotates into the eigenbasis ($B^\top x$). 0.0.4 used $B x$, a different basis.
- The setting is called `eigen_crossover` since 1.1 (it was `eigenvalue_crossover`; the old name still
  works, with a deprecation warning).
