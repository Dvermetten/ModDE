# Concepts

## Modules, settings and the optimizer

- **Modules** are the algorithm's building blocks, chosen by option name, for
  example `mutation_base="TARGET"` or `bound_correction="MIRROR"`.
- **Settings** are the numbers: population size `lambda0`, initial `F0` and
  `CR0`, archive rate, and so on. Many belong to a module and only have an
  effect when that module is active.
- Both are passed by name; [Parameters](parameters.md) lists them all.

The usual way to configure a run is a **preset with keyword settings on top**, or
keyword settings alone (on top of classic DE):

```python
import numpy as np
import modde

def sphere(x):
    return float(np.sum(x ** 2))

opt = modde.ModularDE(sphere, budget=10_000, dim=5, lb=-5, ub=5, preset="L-SHADE", archive_rate=1.5)
```

Two more ways exist, mainly for tuning and for tools:

| You pass | Result | Typical use |
|---|---|---|
| keyword settings only | classic DE with your changes | building a variant yourself |
| `preset="L-SHADE"` + keyword settings | the preset, with your settings on top | starting from a known algorithm |
| `config=...` + keyword settings | the configuration (a ConfigSpace configuration or a dict), with your settings on top | running what a tuner proposed |
| `settings=...` (complete core settings) | exactly these settings; nothing else may be passed | tools that build settings themselves |

A preset and a configuration cannot be combined (a configuration is complete and
would replace the preset); `modde.get_presets(dim)[name]` gives a preset as a
configuration, for example to warm-start a tuner.

When an optimizer is created, the settings are **resolved**: defaults are filled
in, derived values are computed (for example `lambda_min` from the mutation), and
everything is validated.

**A value you set is never changed.** If it cannot work with the chosen modules
(say, a population too small for the mutation), you get an error saying why. If it
has no effect, you get a `UserWarning` that names the rule:

```
pbest_rate has no effect: it is used only when pbest_sampling = FIXED or LINEAR (here: RANDOM)
```

Values that only a preset set do not cause such warnings (the preset is not wrong
because you changed a module).

### Seeing what a run does

`opt.describe()` lists the settings that have an effect, grouped by module, with
where each value came from:

```python
print(opt.describe())
```

```
ModularDE, d = 5, preset L-SHADE
...
Archive
  use_archive = True           (preset)
  archive_content = PARENTS    (default)
  archive_selection = UNION    (default)
  archive_rate = 1.5           (user)
...
```

The sources are `user` (set by you), `preset`, `default`, `derived` (computed from
other settings) and `problem` (the bounds of an ioh problem). The same values as
keyword arguments:

```python
everything = opt.settings_dict()                  # every value, incl. defaults and the seed
used = opt.settings_dict(active_only=True)        # only the settings that have an effect
mine = opt.settings_dict(user_only=True)          # what was set explicitly, plus the seed
again = modde.ModularDE(sphere, dim=5, **mine)    # the same run again (incl. bounds, budget, seed)
```

`opt.settings` returns a copy of the core settings (changing it has no effect on
the optimizer). Its module options can be read directly (`opt.settings.mutation_base`,
also `opt.settings.modules.mutation_base`). Numeric values also record their
provenance in the core (`opt.settings.provenance["lambda0"]`: `USER`, `PROBLEM`,
`DEFAULT` or `DERIVED`; a preset's values count as `USER` there, `describe()` tells
them apart). `opt.settings.warnings` holds the warnings of the core.
`opt.settings_dict()` is in the problem's sign; for core `Settings` objects,
`modde.settings_to_dict` does the same in the optimizer's minimisation sign.

## One generation

```
0. sample_parameters   F and CR for this generation (constant, SHADE, jDE, ...)
1. mutate              donor vectors
2. crossover           trial vectors
3. correct_bounds      repair coordinates outside the bounds
4. evaluate            at most the remaining budget
5. select              one-to-one selection
6. [oppositional jump] optional
7. adapt               archive, parameter memories, population size
```

Each step can be called on its own (`opt.mutate()`, ...), and the state can be
inspected between steps. Populations are `(n, d)` arrays. Writable state can be
assigned between steps; shapes are checked. `step()` also refreshes the population
statistics; after calling the steps yourself, call `opt.update_stats()`.
`dir(opt)` lists all of it.

### State reference

| Attribute | Meaning | Writable |
|---|---|---|
| `population`, `fitness` | the population and its objective values (problem's sign) | yes |
| `lambda_` | current population size | |
| `F`, `CR` | stored F and CR of each individual (jDE; initially `F0`, `CR0`) | yes |
| `F_used`, `CR_used` | F and CR used by each individual in this generation | yes |
| `CR_actual` | fraction of coordinates each trial took from its donor | |
| `donors` | donor vectors of this generation | yes |
| `trials`, `trials_corrected` | trial vectors before and after bound correction (the evaluated points) | `trials` |
| `trial_fitness` | objective values of the trials (problem's sign; ±inf if not evaluated) | yes |
| `corrected_mask` | per trial: whether bound correction changed it | |
| `last_parents` | per individual: the population members its donor used | |
| `crossover_was_exp`, `crossover_was_eigen` | whether this generation used exponential / eigenbasis crossover | |
| `opposites` | the opposite points of the last oppositional jump | |
| `archive`, `archive_capacity` | archive members and capacity | |
| `archive_prob`, `archive_used` | adaptive archive probability, and per trial whether its member came from the archive (`archive_selection="ADAPTIVE"`) | |
| `memory_F`, `memory_CR`, `memory_index` | SHADE memories and the slot updated next | `memory_F`, `memory_CR` |
| `success` | the record of the last selection (successful F, CR, improvements) | |
| `arm_of`, `arm_shares`, `arm_memories` | ensemble: arm of each individual, the arms' shares, their own memories | |
| `progress` | fraction of the budget used | |
| `restart_pending` | the next batch is a new initialisation (`restarts=True`) | |
| `stop_requested` | set to end the run at the next check | yes |
| `initialized` | whether the population has been initialised | |
| `settings` | a copy of the resolved settings | |
| `stats` | counters and statistics: `evaluations`, `generation`, `restarts`, `success_rate`, `best_x`, `best_f`, `nan_evaluations`, and the tracked values below | |

`best_x`, `best_f` and `evaluations` are also attributes of the optimizer.

## Problems and budget

`modde` works on [ioh](https://iohprofiler.github.io/) problems. A plain
function is wrapped as one automatically (`wrap=False` to opt out). The problem
counts the evaluations, and the budget applies to that count; the default budget
is `10000 * dim`. If the problem already has evaluations when a run starts, modde
warns and counts them too.

- **Maximisation** problems (ioh `optimization_type=MAX`) are handled by
  minimising $-f$ internally. Everything you see or pass is in the problem's own
  sign: `best_f`, `fitness`, `trial_fitness`, `target` and `initial_fitness`.
- **NaN** objective values are treated as $+\infty$ (worse than any number), with
  a `RuntimeWarning`. Infinite values are allowed, e.g. as a penalty.
- **Divergence:** if a coordinate of the population gets more than $10^{10}$ box
  widths away from the centre of the bounds, modde warns once (`RuntimeWarning`)
  and lets the run continue unchanged. This can only happen with
  `bound_correction="NONE"`, on a region outside the bounds where the objective is
  flat or keeps improving; left alone, the coordinates eventually overflow to
  $\pm\infty$ or NaN, and the objective then receives such points.

!!! tip "Speed"
    Wrapping a plain function as an ioh problem costs a few microseconds per evaluation, because ioh
    calls your function once per point. For cheap functions that accept a whole `(n, d)` array, pass
    `wrap=False, vectorized=True` to skip ioh and evaluate a whole generation per call. This is several
    times faster, but the optimizer then counts the budget itself, and ioh logging is not available.

## When does a run stop?

A run stops as soon as one of these holds (checked after every batch of evaluations):

1. the **budget** is used up;
2. the **target** is reached: `f <= target` for a `target` you passed (`f >= target` for
   maximisation problems), or the ioh problem's own final target (BBOB and other ioh
   suites have one; a wrapped plain function has none unless you pass `target`);
3. **`max_generations`** generations are done (if set).

The rest of the generation is then skipped. A batch is always evaluated
completely, so a run can use a few evaluations more than the point where the
target was hit (at most one population). If a problem has already reached its
target before the run (for example when it is reused), the run stops
immediately; call `problem.reset()` to start again.

## Tracked attributes

These attributes of the optimizer describe its state as single numbers. You can
read them at any time, record them once per generation with `track`, and log
them with ioh.

| Attribute | Meaning |
|---|---|
| `generation` | completed generations |
| `lambda_` | current population size |
| `archive_size` | number of solutions in the archive |
| `diversity` | mean over the coordinates of the population's standard deviation, relative to the width of the bounds |
| `F_mean`, `CR_mean` | mean F and CR used in the last generation |
| `F_memory_mean` | mean of the SHADE F memory (NaN without SHADE F adaptation) |
| `CR_memory_mean` | mean of the SHADE CR memory, terminal slots as 0 (NaN without SHADE CR adaptation) |
| `success_rate` | share of trials selected in the last generation |
| `archive_prob` | probability of taking the archive member from the archive (`archive_selection="ADAPTIVE"`; 0.5 otherwise) |
| `restarts` | restarts so far (`restarts=True`) |
| `popmean`, `popstd` | mean and standard deviation over all coordinates of all individuals pooled (as in 0.0.4; this is not a diversity measure, see `diversity`) |
| `corr_so_far` | number of evaluated points changed by bound correction so far |
| `curr_F`, `curr_CR` | F and CR used for the point just evaluated |
| `corrected` | 1 if bound correction changed the point just evaluated, else 0 |
| `ED` | distance between the corrected and the uncorrected point (normalised space; 0 if not corrected) |
| `CS` | cosine similarity of the steps from the parent to the corrected and to the uncorrected point (0 if not corrected) |

`modde.statistic_info()` gives the same descriptions in code.

!!! warning "Per-evaluation values need `track_evaluations=True`"
    `curr_F`, `curr_CR`, `corrected`, `CS` and `ED` refer to a single point. They
    are only kept up to date with `track_evaluations=True`, which evaluates one
    point at a time; otherwise `curr_F` and `curr_CR` are NaN. The population
    statistics are updated once per generation either way.

### History

`opt.history` holds one value per generation of `generation`, `evaluations`
and `best_f`, and of every statistic named in `track`. Besides the names above,
`track` takes your own functions of the optimizer, named by their `__name__` or
as `(name, function)` pairs:

```python
def spread(opt):
    return opt.population.std(axis=0).mean()

opt = modde.ModularDE(problem, budget=50_000, preset="L-SHADE",
                      track=["lambda_", "diversity", "F_mean", spread])
opt.run()
opt.history["diversity"]      # numpy array, one value per generation
```

`step()` (and `tell()` for `AskTellDE`) records a row after every generation.
When you run the single steps yourself, call `opt.record()` to add one.

### Logging with ioh

`log_to` writes the run in the IOHprofiler format, for IOHanalyzer:

```python
opt = modde.ModularDE(problem, budget=50_000, preset="jSO", seed=3,
                      track=["diversity", "F_mean"], log_to="data/jSO")
opt.run()
```

With a folder path, modde creates an `ioh.logger.Analyzer` there (the folder
name is also the algorithm name), stores every resolved setting, the preset and
the modde version as experiment attributes and the seed as a run attribute,
logs the tracked statistics next to the objective values, and closes the logger
when the run ends. To collect several runs in one data set, pass an ioh logger
of your own instead: modde attaches it to the problem and watches the tracked
statistics, but leaves it open (call `problem.reset()` between runs and
`logger.close()` at the end). `log_to` needs an ioh problem; plain callables
are wrapped as one by default.

The attributes can also be watched by any ioh logger directly
(`logger.watch(opt, ["curr_F", "corrected"])`).

## Ask-tell

`modde.AskTellDE` lets you evaluate the points yourself (see the
[ask-tell notebook](notebooks/03_ask_tell.ipynb)). It always minimises (tell
$-f$ to maximise), counts the budget itself, and returns smaller batches near
the end of the budget. A batch may consist of opposite points when
oppositional generation is on. Once the run is finished, `stop` is true and
`ask()` raises `StopIteration`. For the same seed it follows exactly the same
trajectory as `ModularDE.run()`. Its state (the table above) can be read but not
assigned, and the core's methods (`run`, `mutate`, ...) are not available on it,
since they would bypass ask and tell; `describe()` and `settings_dict()` work as
for `ModularDE`.
