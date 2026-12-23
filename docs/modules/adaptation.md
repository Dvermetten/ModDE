# F and CR control

The scale factor $F$ and crossover rate $CR$ can be constant or adapted during
the run. F and CR are controlled **independently**: any F method can be
combined with any CR method (for example SHADE for F and jDE for CR).

Every generation, the values *used* by each individual, $F_i$ and $CR_i$, are
drawn first (step 0). After selection, the method learns from the successful
individuals (step 7).

## How it works

### Constant (`NONE`, default)

$F_i = $ `F0` and $CR_i = $ `CR0` throughout.

### Success-rate F (`SUCCESS_RATE`)

L-SRTDE's rule for F: with $SR$ the share of trials selected in the previous
generation (ties included; 0.5 before the first generation and after a
restart),

$$
F_i \sim N\big(0.4 + 0.25 \tanh(5 \cdot SR),\ 0.02\big),
$$

redrawn until $0 \le F_i \le 1$. When many trials succeed, F rises towards
0.65; when few succeed, it falls towards 0.4. The constants are L-SRTDE's.
The success rate is available as `stats.success_rate` and also drives
`pbest_sampling="SUCCESS_RATE"` ([Mutation](mutation.md)). F has no memory, so
it combines with any CR method, e.g. a SHADE-family CR memory.

### SHADE family

Success-history memories $M_F$ and $M_{CR}$ with $H = $ `memory_size` slots,
initialised with `F0` and `CR0`. For F the method is called `SHADE` (L-SHADE adapts
F the same way, so `adaptation_method_F="LSHADE"` is accepted as well); for CR,
`SHADE` and `LSHADE` differ in the update (below). Per individual a slot $r_i$ is drawn
uniformly, and

- $CR_i = \operatorname{clip}_{[0,1]}\big(N(M_{CR}[r_i],\ \text{shade\_scale\_CR})\big)$;
- $F_i \sim \operatorname{Cauchy}(M_F[r_i],\ \text{shade\_scale\_F})$; while
  $F_i \le 0$ it is redrawn, then it is truncated to $F_i \le 1$. With
  `shade_F_redraw="NEW_SLOT"` (default, the SHADE paper) each redraw uses a new
  slot $r_i$ (for F only); with `"SAME_SLOT"` it uses the same slot, as the
  original code of L-SHADE, iL-SHADE and jSO does. `SHADE_MODIFIED` uses the mean
  of all memory slots as location instead of slot $r_i$.

With a fixed slot, one slot always gives the location $0.9$ for both F and
CR. `memory_fixed_slot="LAST"` (iL-SHADE, jSO) fixes the last of the $H$
slots, whatever is stored in it; `"EXTRA"` (LSHADE-RSP) adds a slot $H + 1$ that
is drawn like the others, so all $H$ memory slots still adapt.

The successful CR values are the sampled $CR_i$, or with
`memory_CR_record="ACTUAL"` (L-SRTDE) the fraction of coordinates the trial
actually took from the donor. With binomial crossover that is at least $1/d$,
so the memory learns what crossover did rather than what was asked for.

After selection, if there were improvements, one memory slot $k$ (cycling
through the memory) is updated with weighted means of the successful values,

$$
L_F = \frac{\sum w_j F_j^2}{\sum w_j F_j} \quad\text{(Lehmer mean)},\qquad
L_{CR} = \begin{cases}\sum w_j CR_j & \texttt{SHADE}\\[2pt] \dfrac{\sum w_j CR_j^2}{\sum w_j CR_j} & \texttt{LSHADE}\end{cases}
$$

$$
M_F[k] \leftarrow (1 - c)\, M_F[k] + c\, L_F, \qquad M_{CR}[k] \leftarrow (1 - c)\, M_{CR}[k] + c\, L_{CR},
$$

with $c = $ `memory_learning_rate`. The default $c = 1$ replaces the slot
(SHADE); $c = 0.5$ averages it with the old value (iL-SHADE, jSO), and JADE's
smoothing is $c = 0.1$ with a single slot. The weights $w_j$ (`memory_weights`,
normalised to sum 1) are

- `IMPROVEMENT` (default, SHADE): $w_j \propto \Delta f_j$, the fitness gain.
  Improvements of a parent with $f = +\infty$ (e.g. a penalty value) have an
  infinite gain and get weight 0;
- `DISTANCE` (DISH): $w_j \propto \lVert u_j - x_j \rVert$, how far the
  successful trial moved from its parent, which rewards exploration;
- `EQUAL` (JADE): $w_j = 1/|S|$, i.e. unweighted means.

`LSHADE` adds L-SHADE's **terminal value**: if all successful CRs of a slot
update are 0, the slot becomes terminal and gives $CR_i = 0$. With
`memory_terminal_CR="STICKY"` (default, the paper) a terminal slot stays
terminal for the rest of the run. With `"NUMERIC"` (the original codes of
L-SHADE, iL-SHADE and jSO) the terminal value is the number $-1$: it is
smoothed like any other value, a negative slot gives $CR_i = 0$, and a later
update can make the slot positive again.

`memory_code_rules="NL_SHADE_RSP"` reproduces the memory update of the
NL-SHADE-RSP code, with three rules:

- there is no terminal value (it replaces `memory_terminal_CR`): the Lehmer mean
  is used, and 0.5 when the weighted sum of the successful CRs is (almost) 0;
- a generation without successful trials sets the current slot to
  $F = CR = 0.5$, without moving on (by default the memory stays unchanged);
- with `adaptation_method_F="SHADE"`, every success records the same F: the one
  drawn last in the generation, before truncation at 1. This is how the
  authors' code behaves (it stores a variable left over from the sampling loop).

It exists so that the `NL-SHADE-RSP` preset reproduces the code.

### Crossover-rate sorting (`CR_sorting`)

With a SHADE-family CR (`SHADE`, `LSHADE`), `CR_sorting=True` sorts the CR
values drawn in a generation and hands them out by fitness: the best
individual gets the smallest CR, the worst the largest. Good individuals
then change few coordinates, and poor ones are rebuilt mostly from their donor.
The values themselves are unchanged, and the memory learns the value each
individual used. NL-SHADE-RSP and NL-SHADE-LBC do this; Stanovov et al. (2023)
studied it on its own.

### jDE

Each individual keeps its own $F$ and $CR$. Each generation, with probability
`jde_tau_F`, a new $F_i = $ `jde_F_lower` $+\ U(0,1) \cdot$ `jde_F_width` is
tried (otherwise the stored value is used), and likewise, with probability
`jde_tau_CR`, a new $CR_i \sim U(0, 1)$. A new value is **kept only if the trial
vector is selected**.

### Limits by budget progress (`parameter_caps`)

Applied to the values drawn by any method, with $t$ the fraction of the budget
used. The limited values are the ones used and learned from.

- **`JSO`**: $CR_i \ge 0.7$ while $t < 0.25$, $CR_i \ge 0.6$
  while $t < 0.5$, and $F_i \le 0.7$ while $t < 0.6$.
- **`ILSHADE`**: $CR_i \ge 0.5$ while $t < 0.25$,
  $CR_i \ge 0.25$ while $t < 0.5$; $F_i \le 0.7$ while $t < 0.25$,
  $F_i \le 0.8$ while $t < 0.5$, and $F_i \le 0.9$ while $t < 0.75$.

(modde 1.0 called the jSO limits `use_jso_caps=True`; that name still works, with a
deprecation warning.)

## Example

SHADE adaptation for F, jDE for CR:

```python
import numpy as np
import modde

def sphere(x):
    return float(np.sum(x ** 2))

x, f, *_ = modde.fmin(sphere, budget=5000, dim=10, lb=-5, ub=5,
                      adaptation_method_F="SHADE", adaptation_method_CR="JDE", memory_size=10)
```

JADE's parameter adaptation: one memory slot, unweighted means, smoothing with
$c = 0.1$ (the `JADE` preset adds JADE's mutation and archive):

```python
x, f, *_ = modde.fmin(sphere, budget=5000, dim=10, lb=-5, ub=5,
                      adaptation_method_F="SHADE", adaptation_method_CR="SHADE", memory_size=1,
                      memory_weights="EQUAL", memory_learning_rate=0.1)
```

With an ioh logger, `curr_F` and `curr_CR` (the values used for the individual
just evaluated; needs `track_evaluations=True`) and `F_memory_mean` can be
logged; see [tracked attributes](../concepts.md#tracked-attributes) and the
[tracking tutorial](../notebooks/05_tracking.ipynb).

## Options and parameters

<!-- modde:params adaptation -->

## Interactions

<!-- modde:interactions adaptation -->

## Changes from 0.0.4

- jDE draws new values with probability $\tau$ (0.0.4 inverted this, drawing new values 90 % of the time) and keeps them only after a successful trial.
- SHADE updates the F memory with the weighted **Lehmer** mean, as in the paper (0.0.4 used the arithmetic mean).
- The jSO limits are lower bounds on CR, as in jSO (0.0.4 capped CR from above).
- `LSHADE` (Lehmer mean for CR plus the terminal value) is new; it makes the `L-SHADE` preset paper-exact.
- The constants that 0.0.4 hard-coded (jDE $\tau$ and F range, SHADE scales) are parameters.
