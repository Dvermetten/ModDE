# Mutation

Mutation creates one **donor vector** $v_i$ per individual from a base vector,
an optional "-to-X" term and a number of difference vectors. The default is
DE/rand/1: $v_i = x_{r_0} + F_i (x_{r_1} - x_{r_2})$.

## How it works

With $n = $ `mutation_n_comps`:

$$
v_i = b_i
\;+\; F^{\text{ref}}_i \,(x^{\text{ref}}_i - x_i)
\;+\; F_i\,(x_{r_1} - \tilde{x}_{r_2})
\;+\; \sum_{k=2}^{n} F_i\,(x_{r_{2k-1}} - x_{r_{2k}})
$$

- **Base vector** $b_i$ (`mutation_base`): `RAND` $x_{r_0}$, `BEST` the best
  individual, `TARGET` $x_i$ itself.
- **Reference term** (`mutation_reference`, left out for `NONE`):
  $x^{\text{ref}}_i$ is a random member (`RAND`), the best (`BEST`) or a
  p-best individual (`PBEST`). Together with `mutation_base="TARGET"` this gives
  the "current-to-X" strategies, e.g. JADE's current-to-pbest/1. The term is
  always relative to the **target** $x_i$, whatever the base vector: with
  `mutation_base="RAND"` and `mutation_reference="BEST"` the donor is
  $x_{r_0} + F(x_{\text{best}} - x_i) + \dots$, not the textbook DE/rand-to-best
  ($x_{r_0} + F(x_{\text{best}} - x_{r_0})$).
- **Difference vectors:** $n \ge 0$ terms, each with its own pair of random
  members. With $n = 0$ there are none, which is useful only together with a
  reference term: without one, a `TARGET` base never moves and a `BEST` base
  collapses the population (you get a warning). With a `BEST` reference and
  $n = 0$, the best individual's own donor is itself.
- **Archive:** with `use_archive=True`, the second vector of the *first*
  difference term, $\tilde{x}_{r_2}$, is drawn from the population and the
  archive together ($P \cup A$), as in JADE. See
  [Selection and archive](selection_archive.md).

All random members of one donor ($r_0, r_1, \dots$) are distinct and differ from
$i$. The best and p-best individuals need not be.

### p-best (`mutation_reference="PBEST"`)

The population is sorted by $f$, and $x^{\text{ref}}_i$ is drawn uniformly from
the best members (the pool). `pbest_sampling` sets the fraction $p$ and which
parameters are used:

| `pbest_sampling` | $p$ | Parameters used | Pool size |
|---|---|---|---|
| `RANDOM` (default; SHADE) | $p_i \sim U(2/\lambda,\ \text{pbest\_rate\_max})$ per individual | `pbest_rate_max` | $\max(1, \operatorname{round}(p_i\lambda))$ |
| `FIXED` (JADE, L-SHADE) | `pbest_rate` | `pbest_rate` | $\max(1, \operatorname{round}(p\lambda))$ |
| `LINEAR` (iL-SHADE, jSO, LSHADE-RSP, NL-SHADE-RSP) | from `pbest_rate` to `pbest_rate_end`, linear in $t$ | `pbest_rate`, `pbest_rate_end` | $\max(2, \operatorname{round}(p\lambda))$ |
| `SUCCESS_RATE` (L-SRTDE) | `pbest_sr_rate` $\cdot \exp(-$`pbest_sr_decay`$\cdot SR)$ | `pbest_sr_rate`, `pbest_sr_decay` | $\max(2, \lfloor p\lambda \rfloor)$ |

The pool sizes are rounded as in each algorithm's code. In detail:

- `RANDOM` (SHADE): $p_i \sim U(2/\lambda,\ \text{pbest\_rate\_max})$, drawn per individual
  (if `pbest_rate_max` $< 2/\lambda$, $p_i = 2/\lambda$);
- `FIXED` (JADE, L-SHADE): $p_i = $ `pbest_rate`;
- `LINEAR` (iL-SHADE, jSO): $p$ changes linearly with the fraction $t$ of the
  budget used, from `pbest_rate` to `pbest_rate_end` (default: half of
  `pbest_rate`, as in jSO's 0.25 → 0.125). The pool has at least 2 individuals.
  An end value above `pbest_rate` gives an increasing schedule (LSHADE-RSP:
  0.085 → 0.17).
- `SUCCESS_RATE` (L-SRTDE): $p = $ `pbest_sr_rate` $\cdot \exp(-$`pbest_sr_decay`$\cdot SR)$,
  where $SR$ is the share of trials selected in the previous generation (see
  [F and CR control](adaptation.md#success-rate-f-success_rate)). Many
  successes give a small, greedy pool; few successes a large one. The pool has
  at least 2 individuals. L-SRTDE uses 0.7 and 7.

With `pbest_exclude_until` > 0, the p-best individual differs from the target
$x_i$ while $t <$ `pbest_exclude_until`: iL-SHADE and jSO use 0.5, the first
half of the budget; NL-SHADE-RSP uses 1.0, the whole run. The default 0 never
excludes the target.

### Rank-based selection (`donor_selection`)

By default (`UNIFORM`) the members of the difference vectors are drawn
uniformly. With `LINEAR_RANK` or `EXP_RANK`, better individuals are drawn more
often: with the population sorted by $f$ (rank $k = 0$ is the best), rank $k$
has weight

- `LINEAR_RANK` (LSHADE-RSP): $\lambda - k$;
- `EXP_RANK` (L-SRTDE, NL-SHADE-RSP): $\exp(-\text{rank\_pressure} \cdot k / \lambda)$
  (L-SRTDE uses a pressure of 3, NL-SHADE-RSP 1).

`donor_selection_roles` says which member of each difference vector
$x_{r_1} - x_{r_2}$ is drawn by rank: `R1`, `R2` or `BOTH` (default). The other
is drawn uniformly. Ranked members are still distinct and differ from $i$, and
they also differ from the best or p-best individual of the reference term when
the population is large enough, as in the original codes. With an archive and a
ranked $r_2$, $\tilde{x}_{r_2}$ comes from the archive with probability
$|A| / (|A| + \lambda)$ and otherwise from the population by rank (LSHADE-RSP).

### Adaptive archive probability (`archive_selection="ADAPTIVE"`, NL-SHADE-RSP)

By default the archive member $\tilde{x}_{r_2}$ is drawn from $P \cup A$, so the
archive's share follows its size. With `archive_selection="ADAPTIVE"` it is taken
from the archive with probability $p_A$ and otherwise from the population (as
$x_{r_2}$, uniformly or by rank). $p_A$ starts at 0.5. After every generation it
compares the mean relative improvement $(f_i - f(u_i))/|f_i|$ of the selected
trials that used an archive member with that of the others:
$p_A = \bar g_A / (\bar g_A + \bar g_P)$, kept within $[0.1, 0.9]$ (0.5 when no
archive trial improved). As in the authors' code, $\bar g_A$ divides the summed
gains of the archive trials by the number of *selected* archive trials, and
$\bar g_P$ divides the others' sum by the number of the remaining trials. The
current value is `archive_prob`.

### Ordered donors (`mutation_ordered_donors`)

The '-to-X' member and the first difference pair are drawn as usual and then
sorted by fitness: the best of the three becomes the '-to-X' member, the median
$x_{r_1}$ and the worst $x_{r_2}$. The difference vector then always points from a
worse to a better point. With `mutation_reference="PBEST"` this is
DE/current-to-ord_pbest/1 (EBSHADE, mLSHADE-RL), with `"RAND"` current-to-ord_best
(three random members). All three come from the population, so the first
difference does not use the archive.

### Weighted F (`mutation_use_weighted_F`, jSO)

Only the reference term uses $F^{\text{ref}}_i = w(t) F_i$, with $w = 0.7$ while
$t < 0.2$, $0.8$ while $t < 0.4$, and $1.2$ afterwards. Without it,
$F^{\text{ref}}_i = F_i$.

### Scale of the reference term (`mutation_reference_scale`)

Instead of $F$, the '-to-X' term can be scaled by a uniform random $K \sim U(0, 1)$:
one per individual (`UNIFORM`, CoDE and MPEDE) or one per coordinate
(`UNIFORM_PER_COORDINATE`, EPSDE). DE/current-to-rand/1 is

```python
modde.ModularDE(problem, mutation_base="TARGET", mutation_reference="RAND",
                mutation_reference_scale="UNIFORM", crossover="NONE")
```

that is, $u_i = x_i + K_i (x_r - x_i) + F_i (x_{r_1} - x_{r_2})$ without crossover.

## Example

DE/current-to-pbest/1 with archive (the mutation of JADE, SHADE and L-SHADE):

```python
import numpy as np
import modde

def sphere(x):
    return float(np.sum(x ** 2))

x, f, *_ = modde.fmin(sphere, budget=5000, dim=10, lb=-5, ub=5,
                      mutation_base="TARGET", mutation_reference="PBEST",
                      pbest_sampling="FIXED", pbest_rate=0.11, use_archive=True)
```

## Options and parameters

<!-- modde:params mutation -->

## Interactions

<!-- modde:interactions mutation -->

## Changes from 0.0.4

- `mutation_n_comps=2` uses two different pairs of parents (0.0.4 added the same difference twice, so DE/rand/2 was DE/rand/1 with $2F$).
- Random parents are distinct from each other, not only from the target.
- `pbest_rate` is a fixed $p$ as in JADE (0.0.4's `pbest_value` drew $p_i \sim U(0, p)$).
- Weighted F applies to the reference term only, as in jSO (0.0.4 scaled every term).
- The archive term draws from $P \cup A$, as in JADE (0.0.4 drew from the archive only).
