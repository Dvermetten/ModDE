# Presets

Presets are well-known DE variants expressed as module settings. Use one by
name, and override any of its settings:

```python
import numpy as np
import modde

def sphere(x):
    return float(np.sum(x ** 2))

x, f, *_ = modde.fmin(sphere, budget=10000, dim=10, lb=-5, ub=5, preset="L-SHADE")
x, f, *_ = modde.fmin(sphere, budget=10000, dim=10, lb=-5, ub=5, preset="L-SHADE", memory_size=10)
```

Presets are also available as configurations of the
[configuration space](notebooks/02_configurations.ipynb), for example to
warm-start a tuner: `modde.get_presets(dim)["L-SHADE"]`.

<!-- modde:preset_table -->

*Follows* says what a preset reproduces: the algorithm's paper, the authors' code
(where the paper leaves out details that change the results), or an approximation
(some mechanism has no modde module; the notes say which). See
[Papers and original code](modules/index.md#papers-and-original-code).

## Choosing a configuration

There is no best configuration for every problem, but some starting points are
reasonable:

- **A baseline:** `DE`, classic DE/rand/1/bin. Simple and well understood; a new
  variant should at least beat it.
- **General use:** `L-SHADE` or `jSO`. Both adapt F and CR from successful trials,
  use current-to-pbest mutation with an archive, and shrink the population during
  the run. They come from the CEC competitions (L-SHADE won in 2014; jSO, its
  refinement, placed second in 2017) and are strong across most benchmark problems.
- **Multimodal problems with a large budget:** `NL-SHADE-RSP` (a large initial
  population that shrinks non-linearly; CEC 2021 winner), or any preset with
  `restarts=True`.
- **Rotated or badly scaled problems:** classic DE's binomial crossover depends on the
  coordinate system; `eigen_crossover=True` makes it rotation invariant.
- **Your own design:** start from a preset and change modules by name; the module
  pages explain each option, and `opt.describe()` shows what a run uses. To search
  the design space automatically, use the
  [configuration space](notebooks/02_configurations.ipynb) with a tuner. To start
  small, `get_configspace(dim, simplified=True)` has only the main modules (mutation,
  archive, crossover, bound correction, F/CR control, population size reduction and
  restarts, 15 hyperparameters instead of 65); everything else keeps its default.

Settings that depend on the dimension (such as L-SHADE's $\lambda_0 = 18d$)
are computed for the problem's dimension. Below, they are shown for $d = 10$
and $d = 30$.

Presets that follow an **approximation** lack mechanisms of the original algorithm
that modde has no module for; their notes say which. `JADE-like` and `jSO-like` are
deprecated (use `JADE` and `jSO`); they still work, with a warning. `DE`, `jDE`, `SHADE` and
`L-SHADE` have been validated against independent implementations of the papers,
and `L-SHADE`, `iL-SHADE`, `jSO`, `LSHADE-RSP` and `NL-SHADE-RSP` against the authors' competition
code or its published runs (see [Validation](validation.md)).

<!-- modde:presets -->
