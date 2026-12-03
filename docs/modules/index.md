# Module reference

modde's DE is one algorithm assembled from modules. Every module has a default
that gives **classic DE/rand/1/bin**. Each page below explains what one group of
modules does (with the exact formulas), lists its options and parameters, and
summarises how its options combine with the rest, based on the
[interaction study](../interactions.md) (which covers the options of modde 1.0).

| Step of a generation | Page | Settings |
|---|---|---|
| (once) create the initial population | [Initialisation](initialization.md) | `base_sampler`, `oppositional_initialization`, `oversampling_factor`, `initial_population` |
| 0. draw F and CR for this generation | [F and CR control](adaptation.md) | `adaptation_method_F`, `adaptation_method_CR`, `parameter_caps`, `CR_sorting` |
| 1. mutation: donor vectors | [Mutation](mutation.md) | `mutation_base`, `mutation_reference`, `mutation_n_comps`, `pbest_sampling`, `donor_selection`, `mutation_ordered_donors`, `mutation_reference_scale`, `mutation_use_weighted_F` |
| 2. crossover: trial vectors | [Crossover](crossover.md) | `crossover`, `crossover_bin_CR`, `crossover_exp_wrap`, `eigen_crossover`, `eigen_crossover_subset` |
| 3. repair coordinates outside the bounds | [Bound correction](bound_correction.md) | `bound_correction` |
| 4–5. evaluate, one-to-one selection | [Selection and archive](selection_archive.md) | `use_archive`, `archive_content`, `archive_selection` |
| 6. optional opposition-based jump | [Oppositional generation](oppositional_generation.md) | `oppositional_generation` |
| (any step) several operator configurations side by side | [Operator ensemble](ensemble.md) | `ensemble`, `ensemble_assignment`, `ensemble_credit` |
| 7. update archive, memories and population size | [Population size](population_size.md), [F and CR control](adaptation.md) | `population_reduction`, `restarts` |

## Short descriptions for tools

Every module and every setting has a short description (two or three lines of plain
text) for tools that show modde's options to users, such as a tuning interface or a
dashboard. The descriptions of the modules are listed below; those of the settings are
the *Short description* rows of the module pages and the [Parameters](../parameters.md)
page. To get them in code:

```python
import modde

modde.module_info("mutation")      # one module; module_info() gives all as a dict
modde.setting_info("use_archive")  # one setting; setting_info() gives all as a dict

cs = modde.get_configspace(dim=10)  # also with simplified=True
cs["use_archive"].meta              # {"module": "archive", "info": "Keep an archive ..."}
cs.meta["modde_modules"]["archive"] # {"title": "Archive", "info": "An optional store ..."}
```

The `module` in a hyperparameter's `meta` is the key of `module_info()` and of
`cs.meta["modde_modules"]`, so a tool can group the hyperparameters by module. When a
space is saved as JSON, ConfigSpace keeps each hyperparameter's `meta` but not the
space's own `meta`; take the module descriptions from `modde.module_info()` then.

<!-- modde:module_info -->

## Notation

| Symbol | Meaning |
|---|---|
| $d$ | dimension |
| $\lambda$ | current population size (`lambda0` at the start) |
| $x_i$, $f_i$ | individual $i$ of the population and its objective value |
| $v_i$, $u_i$ | donor and trial vector of individual $i$ |
| $F_i$, $CR_i$ | scale factor and crossover rate used for individual $i$ in this generation |
| $x_{r}$ | a population member drawn uniformly at random; all random parents of one donor are distinct and differ from $i$ |
| $t \in [0, 1]$ | progress: evaluations used divided by the budget |
| $\mathrm{lb}, \mathrm{ub}$ | lower and upper bounds |

## Papers and original code

**Modules follow the papers.** Every module is implemented as described in the
paper that introduced it, and the defaults are the papers' choices. Where 0.0.4
deviated from a paper (or had a bug), the new version follows the paper; the
[migration guide](../migration.md) lists the changes.

**The authors' code sometimes differs from the paper**, usually in details the paper
does not state (how a non-positive F is redrawn, what enters the archive, how a
terminal memory value is stored). Where such a detail matters, modde offers the
code's behaviour as an option. These options are marked as *code details*: on each
module page they are collected under "Reproducing the original code", and the
[Parameters](../parameters.md) page marks them. They are not design choices of
their own and are rarely worth tuning.

**Presets say what they follow** (see [Presets](../presets.md)):

- *the paper*: classic DE, jDE, ODE, SHADE, L-SHADE and JADE. For L-SHADE, the
  preset's notes give the three code details that reproduce the authors' code.
- *the authors' code*: iL-SHADE, jSO, LSHADE-RSP and NL-SHADE-RSP, which were
  validated against that code (see [Validation](../validation.md)). Their papers
  leave out details that change the results, so these presets use the code details.
- *an approximation*: DISH and L-SRTDE-like, where a component cannot be
  expressed with modde's modules; their notes say what is missing.
