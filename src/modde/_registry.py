"""Parameter registry: the single source of truth for modde settings (D-C3).

Every setting the optimizer accepts is described exactly once here: its type,
valid values, default rule, when it is active, whether and how it is tuned,
and its documentation. From this module we derive (or test against):

* the C++ ``Settings::resolve()`` defaults (hand-written; a test checks agreement),
* the ConfigSpace (``_build_configspace``; public wrapper comes in Phase 3),
* the named presets (``PRESETS``, D-D2),
* the module reference tables in the docs.

Semantics of each module are specified in ``dev/spec/`` in the repository.
This module has no dependency on the compiled extension.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from ._info import MODULE_INFO, SETTING_INFO

# --------------------------------------------------------------------------- types


@dataclass(frozen=True)
class Condition:
    """The parameter is active when ``parent`` takes one of ``values``."""

    parent: str
    values: tuple


@dataclass(frozen=True)
class Param:
    """Description of one setting.

    Attributes
    ----------
    name: name of the setting (Python keyword argument / ConfigSpace name)
    category: documentation section, matches a file in ``dev/spec/``
    kind: ``"categorical" | "bool" | "int" | "float" | "vector" | "matrix"``
    doc: one-line description
    default: value, or ``callable(dim) -> value``; ``None`` = no static default
    default_doc: human-readable default rule (for docs)
    options: allowed values of a categorical (first = default)
    valid: ``(lo, hi)`` valid range for numeric values (``None`` = unbounded side),
        or ``callable(dim) -> (lo, hi)``
    tune: ConfigSpace range ``(lo, hi)`` or ``callable(dim) -> (lo, hi)``;
        ``None`` = not tunable / not in the ConfigSpace
    log: sample on log scale in the ConfigSpace
    tune_doc: human-readable tuning range when ``tune`` depends on ``dim``
    group: ConfigSpace group (see ``GROUPS``); ignored if ``tune`` is None and
        the parameter is not categorical/bool
    active_when: parameter is active if ANY condition holds (empty = always)
    fidelity: whose code the setting reproduces, if that is its only purpose
    derived: default is DERIVED from other settings (see ``derive_defaults``)
    replaces: the 0.0.4 name(s), for the migration guide
    references: literature
    """

    name: str
    category: str
    kind: str
    doc: str
    default: Any = None
    default_doc: str = ""
    options: tuple = ()
    valid: Any = None
    tune: Any = None
    log: bool = False
    tune_doc: str = ""
    group: str | None = None
    active_when: tuple[Condition, ...] = ()
    derived: bool = False
    replaces: str = ""
    references: tuple[str, ...] = ()
    #: Non-empty: the setting exists to reproduce a detail of an authors' code (named here), not
    #: as a design choice of its own. Such settings are documented apart ("Reproducing the
    #: original code"); they stay in the configuration space, which the presets need.
    fidelity: str = ""

    # helpers -----------------------------------------------------------------
    def default_for(self, dim: int) -> Any:
        return self.default(dim) if callable(self.default) else self.default

    def valid_for(self, dim: int):
        return self.valid(dim) if callable(self.valid) else self.valid

    def tune_for(self, dim: int):
        return self.tune(dim) if callable(self.tune) else self.tune

    @property
    def is_module(self) -> bool:
        return self.kind in ("categorical", "bool")

    @property
    def info(self) -> str:
        """Short plain-language description for tools that show the setting (``_info.py``)."""
        return SETTING_INFO.get(self.name, "")


#: Setting categories in display order, with their titles (docs, ``describe()``).
CATEGORY_TITLES: Mapping[str, str] = {
    "settings": "Problem and run",
    "population_size": "Population size",
    "initialization": "Initialisation",
    "mutation": "Mutation",
    "archive": "Archive",
    "crossover": "Crossover",
    "bound_correction": "Bound correction",
    "adaptation": "F and CR control",
    "oppositional_generation": "Oppositional generation",
    "ensemble": "Operator ensemble",
}

#: ConfigSpace groups. ``modules`` holds every categorical/bool switch plus
#: ``mutation_n_comps``; the numeric groups can be switched on/off (D-C2).
GROUPS = ("modules", "population", "initial_FCR", "module_params")

#: The simplified configuration space (``get_configspace(simplified=True)``): the components
#: of the main line of DE variants (classic DE, JADE, SHADE, L-SHADE, with restarts) and their
#: main numbers. Every other setting keeps its default. Each conditional setting here has its
#: parents here too (checked by the tests).
SIMPLIFIED: tuple[str, ...] = (
    "mutation_base", "mutation_reference", "mutation_n_comps", "use_archive", "crossover",
    "bound_correction", "adaptation_method_F", "adaptation_method_CR", "population_reduction",
    "restarts",
    "lambda0", "F0", "CR0", "archive_rate", "memory_size",
)

# --------------------------------------------------------------------------- references

REF = {
    "storn1997": "Storn & Price, Differential evolution: a simple and efficient heuristic for global optimization over continuous spaces, J. Global Optimization 11, 1997.",
    "zhang2009": "Zhang & Sanderson, JADE: adaptive differential evolution with optional external archive, IEEE TEC 13(5), 2009.",
    "tanabe2013": "Tanabe & Fukunaga, Success-history based parameter adaptation for differential evolution (SHADE), IEEE CEC 2013.",
    "tanabe2014": "Tanabe & Fukunaga, Improving the search performance of SHADE using linear population size reduction (L-SHADE), IEEE CEC 2014.",
    "brest2006": "Brest et al., Self-adapting control parameters in differential evolution: a comparative study on numerical benchmark problems (jDE), IEEE TEC 10(6), 2006.",
    "brest2017": "Brest, Maucec & Boskovic, Single objective real-parameter optimization: algorithm jSO, IEEE CEC 2017.",
    "brest2016": "Brest, Maucec & Boskovic, iL-SHADE: improved L-SHADE algorithm for single objective real-parameter optimization, IEEE CEC 2016.",
    "stanovov2021": "Stanovov, Akhmedova & Semenkin, NL-SHADE-RSP algorithm with adaptive archive and selective pressure for CEC 2021 numerical optimization, IEEE CEC 2021.",
    "stanovov2018": "Stanovov, Akhmedova & Semenkin, LSHADE algorithm with rank-based selective pressure strategy for solving CEC 2017 benchmark problems, IEEE CEC 2018.",
    "stanovov2024": "Stanovov & Semenkin, Success rate-based adaptive differential evolution L-SRTDE for CEC 2024 competition, IEEE CEC 2024.",
    "brest2020": "Brest, Maucec & Boskovic, Differential evolution algorithm for single objective bound-constrained optimization: algorithm j2020, IEEE CEC 2020.",
    "viktorin2019": "Viktorin, Senkerik, Pluhacek, Kadavy & Zamuda, Distance based parameter adaptation for success-history based differential evolution (DISH), Swarm and Evolutionary Computation 50, 2019.",
    "rahnamayan2008": "Rahnamayan, Tizhoosh & Salama, Opposition-based differential evolution (ODE), IEEE TEC 12(1), 2008.",
    "rahnamayan2007": "Rahnamayan, Tizhoosh & Salama, Quasi-oppositional differential evolution (QODE), IEEE CEC 2007.",
    "wang2014": "Wang, Li, Huang & Li, Differential evolution based on covariance matrix learning and bimodal distribution parameter setting (CoBiDE), Applied Soft Computing 18, 2014.",
    "awad2017": "Awad, Ali & Suganthan, Ensemble sinusoidal differential covariance matrix adaptation with Euclidean neighborhood for solving CEC2017 benchmark problems (LSHADE-cnEpSin), IEEE CEC 2017.",
    "stanovov2023": "Stanovov, Kazakovtsev & Semenkin, Crossover rate sorting in adaptive differential evolution, Algorithms 16(3), 133, 2023.",
    "guo2015": "Guo & Yang, Enhancing differential evolution utilizing eigenvector-based crossover operator, IEEE TEC 19(1), 2015.",
    "qin2009": "Qin, Huang & Suganthan, Differential evolution algorithm with strategy adaptation for global numerical optimization (SaDE), IEEE TEC 13(2), 2009.",
    "wu2016": "Wu, Mallipeddi, Suganthan, Wang & Chen, Differential evolution with multi-population based ensemble of mutation strategies (MPEDE), Information Sciences 329, 2016.",
    "sallam2020": "Sallam, Elsayed, Chakrabortty & Ryan, Improved multi-operator differential evolution algorithm for solving unconstrained problems (IMODE), IEEE CEC 2020.",
    "wang2011": "Wang, Cai & Zhang, Differential evolution with composite trial vector generation strategies and control parameters (CoDE), IEEE TEC 15(1), 2011.",
    "mallipeddi2011": "Mallipeddi, Suganthan, Pan & Tasgetiren, Differential evolution algorithm with ensemble of parameters and mutation strategies (EPSDE), Applied Soft Computing 11(2), 2011.",
    "mohamed2019": "Mohamed, Hadi & Jambi, Novel mutation strategy for enhancing SHADE and LSHADE algorithms for global numerical optimization (EBSHADE), Swarm and Evolutionary Computation, 2019.",
    "chauhan2024": "Chauhan, Shivani & Suganthan, Multi-operator ensemble LSHADE with restart and local search mechanisms for single-objective optimization (mLSHADE-RL), arXiv:2409.15994, 2024.",
    "vermetten2023": "Vermetten, Caraffini, Kononova & Baeck, Modular differential evolution, GECCO 2023.",
    # Bound correction (as cited / attributed in vermetten2023 and kononova2022)
    "biedrzycki2019": "Biedrzycki, Arabas & Jagodzinski, Bound constraints handling in differential evolution: an experimental study, Swarm and Evolutionary Computation 50, 2019.",
    "kononova2022": "Kononova, Vermetten, Caraffini, Mitran & Zaharie, The importance of being constrained: dealing with infeasible solutions in differential evolution and beyond, arXiv:2203.03512, 2022.",
    "caraffini2019": "Caraffini, Kononova & Corne, Infeasibility and structural bias in differential evolution, Information Sciences 496, 2019.",
    "kononova2020a": "Kononova, Caraffini, Wang & Baeck, Can compact optimisation algorithms be structurally biased?, PPSN XVI, 2020.",
    "kononova2020b": "Kononova, Caraffini, Wang & Baeck, Can single solution optimisation methods be structurally biased?, IEEE CEC 2020.",
    "vermetten2022c": "Vermetten, van Stein, Kononova & Caraffini, Analysis of structural bias in differential evolution configurations, in: Differential Evolution: From Theory to Practice, Springer, 2022.",
    "padhye2015": "Padhye, Mittal & Deb, Feasibility preserving constraint-handling strategies for real parameter evolutionary optimization, Computational Optimization and Applications 62, 2015.",
    "alvarezbenitez2005": "Alvarez-Benitez, Everson & Fieldsend, A MOPSO algorithm based exclusively on Pareto dominance concepts, EMO 2005.",
}

# --------------------------------------------------------------------------- parameters

_ADAPT_SHADE_F = ("SHADE", "SHADE_MODIFIED")
_ADAPT_SHADE_CR = ("SHADE", "LSHADE")
#: crossover = NONE takes the donor as trial: CR (and the eigenbasis) are not used.
_USES_CR = Condition("crossover", ("BIN", "EXP", "BIN_EXP"))
#: The ensemble's credit parameters are unused when the shares stay fixed.
_CREDIT = Condition("ensemble_credit", ("SUCCESS_RATE", "IMPROVEMENT", "REWARD"))

PARAMS: tuple[Param, ...] = (
    # ---- problem / run ------------------------------------------------------
    Param("dim", "settings", "int", "Search-space dimension. Taken from the problem when it is an ioh problem.",
          valid=(1, None)),
    Param("budget", "settings", "int",
          "Maximum number of evaluations, counted by the problem (D-B3).",
          default=lambda d: 10_000 * d, default_doc="10 000·d (fmin requires a budget)", valid=(1, None)),
    Param("lb", "settings", "vector", "Lower bounds. From the problem; required for plain callables (D-B2).",
          default_doc="from the problem"),
    Param("ub", "settings", "vector", "Upper bounds. From the problem; required for plain callables (D-B2).",
          default_doc="from the problem"),
    Param("target", "settings", "float",
          "Stop when this objective value is reached. ioh problems use their final target.",
          default_doc="ioh final target, else none"),
    Param("max_generations", "settings", "int", "Optional cap on the number of generations.", valid=(1, None)),
    Param("seed", "settings", "int", "Seed of the optimizer's random number generator (D-A13).",
          default_doc="random"),
    Param("track_evaluations", "settings", "bool",
          "Per-evaluation statistics (forces one objective call per point, D-B4).",
          default=False, replaces="init_stats"),
    Param("initial_population", "initialization", "matrix",
          "Optional user-provided initial population (n × d). Replaces sampling (D-A14).",
          replaces="inialize_custom_pop / initialize_custom_population()"),
    Param("initial_fitness", "initialization", "vector",
          "Optional known fitness of initial_population (skips their evaluation)."),

    # ---- population size ----------------------------------------------------
    Param("lambda0", "population_size", "int",
          "Initial population size. A true parameter; no module changes its default (D-D6).",
          default=lambda d: 10 * d, default_doc="10·d",
          valid=(1, None), tune=lambda d: (7, max(200, 50 * d)), log=True, group="population",
          tune_doc="[7, max(200, 50·d)], log scale",
          replaces="lambda_", references=("storn1997",)),
    Param("population_reduction", "population_size", "categorical",
          "Population size schedule during the run: LINEAR (L-SHADE) or NONLINEAR, which shrinks faster "
          "early in the run (NL-SHADE-RSP).",
          options=("NONE", "LINEAR", "NONLINEAR"), group="modules", replaces="lpsr (bool)",
          references=("tanabe2014",)),
    Param("lambda_min", "population_size", "int",
          "Final population size of the reduction schedule.",
          default_doc="min(lambda0, max(4, parents needed + 1))", derived=True, valid=(1, None),
          active_when=(Condition("population_reduction", ("LINEAR", "NONLINEAR")),),
          references=("tanabe2014",)),
    Param("restarts", "population_size", "bool",
          "Restart from a new initial population when the population has converged or stagnates; every "
          "schedule then runs again on the remaining budget (j2020).",
          default=False, group="modules", references=("brest2020",)),
    Param("restart_tol", "population_size", "float",
          "Restart trigger: individuals with |f − f_best| below this count as equal to the best.",
          default=1e-12, valid=(0.0, None), tune=(1e-12, 1e-4), log=True, group="module_params",
          active_when=(Condition("restarts", (True,)),), references=("brest2020",)),
    Param("restart_equal_fraction", "population_size", "float",
          "Restart when more than this fraction of the population (and more than 2) is equal to the best; "
          "1 switches the trigger off.",
          default=0.25, valid=(0.0, 1.0), tune=(0.05, 1.0), group="module_params",
          active_when=(Condition("restarts", (True,)),), references=("brest2020",)),
    Param("restart_stagnation", "population_size", "float",
          "Restart when the population's best has not improved for this fraction of the budget; "
          "1 switches the trigger off.",
          default=0.1, valid=(0.0, None), tune=(0.01, 1.0), log=True, group="module_params",
          active_when=(Condition("restarts", (True,)),), references=("brest2020",)),
    Param("restart_keep_best", "population_size", "bool",
          "At a restart, the best point found so far replaces the worst new individual.",
          default=False, group="modules", active_when=(Condition("restarts", (True,)),)),

    # ---- initialization -----------------------------------------------------
    Param("base_sampler", "initialization", "categorical", "Sampler for the initial population.",
          options=("UNIFORM", "GAUSSIAN", "SOBOL", "HALTON", "LHS"), group="modules",
          replaces="base_sampler ('LHC' renamed to LHS)"),
    Param("oppositional_initialization", "initialization", "categorical",
          "Add (quasi-)opposite points of the sampled points to the initial candidates.",
          options=("NONE", "OPPOSITE", "QUASI_OPPOSITE"), group="modules",
          replaces="oppositional_initialization (bool)",
          references=("rahnamayan2008", "rahnamayan2007")),
    Param("oppositional_initialization_factor", "initialization", "float",
          "Scales the opposite point towards the centre: 1 = full opposition / QODE, 0 = centre (KI-37).",
          default=1.0, valid=(0.0, 1.0), tune=(0.0, 1.0), group="module_params",
          active_when=(Condition("oppositional_initialization", ("OPPOSITE", "QUASI_OPPOSITE")),)),
    Param("oversampling_factor", "initialization", "float",
          "Evaluate ceil(λ0·(1 + factor)) initial candidates and keep the best λ0 (KI-4 fixed).",
          default=0.0, valid=(0.0, None), tune=(0.0, 2.0), group="module_params"),

    # ---- mutation -----------------------------------------------------------
    Param("mutation_base", "mutation", "categorical", "Base vector of the mutation.",
          options=("RAND", "BEST", "TARGET"), group="modules", references=("storn1997",)),
    Param("mutation_reference", "mutation", "categorical",
          "Optional '-to-X' term F·(x_X − x_i) added to the base vector.",
          options=("NONE", "RAND", "BEST", "PBEST"), group="modules", references=("zhang2009",)),
    Param("mutation_n_comps", "mutation", "int",
          "Number of difference vectors F·(x_r − x_s). Integer ≥ 0 in the API (D-A6).",
          default=1, valid=(0, None), tune=(1, 2), group="modules"),
    Param("pbest_sampling", "mutation", "categorical",
          "How p is chosen for p-best: RANDOM per individual p_i ~ U(2/λ, pbest_rate_max) (SHADE), "
          "FIXED p (JADE/L-SHADE), LINEAR from pbest_rate to pbest_rate_end over the budget (jSO, iL-SHADE, "
          "LSHADE-RSP), or from the SUCCESS_RATE SR of the last generation: p = pbest_sr_rate·exp(−pbest_sr_decay·SR) "
          "(L-SRTDE).",
          options=("RANDOM", "FIXED", "LINEAR", "SUCCESS_RATE"), group="modules",
          active_when=(Condition("mutation_reference", ("PBEST",)),),
          replaces="pbest_value (None → RANDOM, float → FIXED)", references=("tanabe2013", "zhang2009")),
    Param("pbest_rate", "mutation", "float",
          "Fixed p: p-best is drawn from the top max(1, round(p·λ)) (KI-25). With LINEAR: the start value.",
          default=0.11, valid=(0.0, 1.0), tune=(0.02, 0.5), group="module_params",
          active_when=(Condition("pbest_sampling", ("FIXED", "LINEAR")),), replaces="pbest_value",
          references=("tanabe2014",)),
    Param("pbest_rate_end", "mutation", "float",
          "LINEAR p: the value at the end of the budget; p-best is drawn from the top max(2, round(p·λ)). "
          "Larger than pbest_rate gives an increasing schedule.",
          default=0.055, default_doc="pbest_rate / 2 (jSO, iL-SHADE); 0.055 in the ConfigSpace",
          derived=True, valid=(0.0, 1.0), tune=(0.02, 0.5),
          group="module_params", active_when=(Condition("pbest_sampling", ("LINEAR",)),),
          references=("brest2016", "brest2017")),
    Param("pbest_sr_rate", "mutation", "float",
          "SUCCESS_RATE p at SR = 0: p = pbest_sr_rate·exp(−pbest_sr_decay·SR); p-best is drawn from the top "
          "max(2, ⌊p·λ⌋) (L-SRTDE: 0.7).",
          default=0.7, valid=(0.0, 1.0), tune=(0.1, 1.0), group="module_params",
          active_when=(Condition("pbest_sampling", ("SUCCESS_RATE",)),), references=("stanovov2024",)),
    Param("pbest_sr_decay", "mutation", "float",
          "SUCCESS_RATE p: decay of p with the success rate SR (L-SRTDE: 7).",
          default=7.0, valid=(0.0, None), tune=(0.0, 15.0), group="module_params",
          active_when=(Condition("pbest_sampling", ("SUCCESS_RATE",)),), references=("stanovov2024",)),
    Param("pbest_exclude_target", "mutation", "bool",
          "During the first half of the budget, the p-best individual differs from the target (iL-SHADE, jSO).",
          default=False, group="modules", active_when=(Condition("mutation_reference", ("PBEST",)),),
          references=("brest2016", "brest2017")),
    Param("pbest_exclude_until", "mutation", "float",
          "pbest_exclude_target: the fraction of the budget during which the p-best individual differs from "
          "the target (iL-SHADE, jSO: 0.5; NL-SHADE-RSP: 1, the whole run).",
          default=0.5, valid=(0.0, 1.0), tune=(0.0, 1.0), group="module_params",
          active_when=(Condition("pbest_exclude_target", (True,)),), references=("brest2017", "stanovov2021")),
    Param("pbest_rate_max", "mutation", "float", "Upper bound of the per-individual random p.",
          default=0.2, valid=(0.0, 1.0), tune=(0.05, 0.5), group="module_params",
          active_when=(Condition("pbest_sampling", ("RANDOM",)),), references=("tanabe2013",)),
    Param("donor_selection", "mutation", "categorical",
          "How the members of the difference vectors are drawn: UNIFORM, or by fitness rank with weights "
          "λ − k (LINEAR_RANK, LSHADE-RSP) or exp(−donor_selection_pressure·k/λ) (EXP_RANK, L-SRTDE, NL-SHADE-RSP) "
          "for rank k (0 = best). Ranked members also differ from the p-best/best reference.",
          options=("UNIFORM", "LINEAR_RANK", "EXP_RANK"), group="modules",
          references=("stanovov2018", "stanovov2021", "stanovov2024")),
    Param("donor_selection_roles", "mutation", "categorical",
          "Which members of each difference vector x_r1 − x_r2 are drawn by rank: R1, R2 or BOTH. With an "
          "archive and R2 ranked, x_r2 comes from the archive with probability |A|/(|A| + λ), else by rank.",
          options=("BOTH", "R1", "R2"), group="modules",
          active_when=(Condition("donor_selection", ("LINEAR_RANK", "EXP_RANK")),),
          references=("stanovov2018", "stanovov2021", "stanovov2024")),
    Param("donor_selection_pressure", "mutation", "float",
          "EXP_RANK: weight exp(−pressure·k/λ) of rank k (L-SRTDE: 3, NL-SHADE-RSP: 1).",
          default=3.0, valid=(0.0, None), tune=(0.5, 10.0), group="module_params",
          active_when=(Condition("donor_selection", ("EXP_RANK",)),), references=("stanovov2021", "stanovov2024")),
    Param("mutation_use_weighted_F", "mutation", "bool",
          "jSO weighted F on the '-to-X' term only: 0.7F / 0.8F / 1.2F by budget progress (KI-24).",
          default=False, group="modules",
          active_when=(Condition("mutation_reference_scale", ("F",)),), references=("brest2017",)),
    Param("mutation_reference_scale", "mutation", "categorical",
          "Scale of the '-to-X' term: F, or K ~ U(0, 1) drawn per individual (UNIFORM: CoDE, MPEDE) or per "
          "coordinate (UNIFORM_PER_COORDINATE: EPSDE). With mutation_base = TARGET, mutation_reference = RAND "
          "and crossover = NONE this is DE/current-to-rand/1.",
          options=("F", "UNIFORM", "UNIFORM_PER_COORDINATE"), group="modules",
          active_when=(Condition("mutation_reference", ("RAND", "BEST", "PBEST")),),
          references=("wang2011", "wu2016", "mallipeddi2011")),
    Param("mutation_ordered_donors", "mutation", "bool",
          "Sort the '-to-X' member and the first difference pair by fitness: the best becomes the '-to-X' member, "
          "then x_r1 (median) and x_r2 (worst), so the difference points to better regions "
          "(current-to-ord_pbest: EBSHADE, mLSHADE-RL code). All three come from the population.",
          default=False, group="modules",
          active_when=(Condition("mutation_reference", ("RAND", "BEST", "PBEST")),),
          references=("mohamed2019", "chauhan2024")),
    Param("use_archive", "archive", "bool",
          "External archive (of replaced parents by default, see archive_content); the second vector of the first difference term is drawn from P ∪ A (KI-27).",
          default=False, group="modules", references=("zhang2009",)),
    Param("archive_content", "archive", "categorical",
          "What enters the archive: the replaced PARENTS (JADE/SHADE/L-SHADE papers) or the successful "
          "TRIALS (Tanabe's L-SHADE code, which produced the published CEC2014 results; KI-48, D-D15).",
          options=("PARENTS", "TRIALS"), group="modules",
          active_when=(Condition("use_archive", (True,)),), references=("zhang2009", "tanabe2014"),
          fidelity="the L-SHADE code (TRIALS)"),
    Param("archive_selection", "archive", "categorical",
          "How x~_r2 of the first difference vector is drawn: uniformly from P ∪ A (UNION), or from A with "
          "NL-SHADE-RSP's ADAPTIVE probability p_A (else from the population, as x_r2), where p_A follows the "
          "relative improvements of trials with and without an archive member, within [0.1, 0.9].",
          options=("UNION", "ADAPTIVE"), group="modules",
          active_when=(Condition("use_archive", (True,)),), references=("stanovov2021",)),
    Param("archive_rate", "archive", "float", "Archive capacity = round(rate · current λ) (D-D4).",
          default=1.0, valid=(0.0, None), tune=(0.5, 3.0), group="module_params",
          active_when=(Condition("use_archive", (True,)),), replaces="archive_size (was overwritten, KI-30)",
          references=("zhang2009", "tanabe2014")),

    # ---- crossover ----------------------------------------------------------
    Param("crossover", "crossover", "categorical",
          "Crossover operator. BIN_EXP: exponential with probability crossover_exp_prob, else binomial, drawn "
          "once per generation for the whole population (NL-SHADE-RSP). NONE: the trial is the donor "
          "(current-to-rand/1 in CoDE, MPEDE and EPSDE).",
          options=("BIN", "EXP", "BIN_EXP", "NONE"), group="modules", references=("storn1997", "wang2011")),
    Param("crossover_exp_prob", "crossover", "float",
          "BIN_EXP: probability that a generation uses exponential crossover.",
          default=0.5, valid=(0.0, 1.0), tune=(0.0, 1.0), group="module_params",
          active_when=(Condition("crossover", ("BIN_EXP",)),), references=("stanovov2021",)),
    Param("crossover_bin_CR", "crossover", "categorical",
          "BIN_EXP: CR of the binomial generations: the individual's ADAPTED CR, or NL-SHADE-RSP's RAMP "
          "(0 in the first half of the budget, then 2t − 1); the exponential generations use the individual's CR.",
          options=("ADAPTED", "RAMP"), group="modules",
          active_when=(Condition("crossover", ("BIN_EXP",)),), references=("stanovov2021",)),
    Param("crossover_exp_wrap", "crossover", "bool",
          "Exponential crossover wraps around from the last coordinate to the first (Storn & Price); without "
          "wrapping the block stops at the last coordinate (NL-SHADE-RSP code).",
          default=True, group="modules",
          active_when=(Condition("crossover", ("EXP", "BIN_EXP")),), references=("storn1997", "stanovov2021"),
          fidelity="the NL-SHADE-RSP code"),
    Param("eigen_crossover", "crossover", "bool",
          "Perform crossover in the eigenbasis (eigenvectors) of the population covariance.",
          default=False, group="modules", active_when=(_USES_CR,),
          references=("guo2015",)),
    Param("eigen_crossover_prob", "crossover", "float",
          "Probability that a generation uses the eigenbasis (drawn once per generation; else the coordinate "
          "basis). CoBiDE and LSHADE-cnEpSin: 0.4.",
          default=1.0, valid=(0.0, 1.0), tune=(0.0, 1.0), group="module_params",
          active_when=(Condition("eigen_crossover", (True,)),), references=("wang2014", "awad2017")),
    Param("eigen_crossover_subset", "crossover", "categorical",
          "Individuals whose covariance gives the eigenbasis: ALL, the BEST fraction by f (CoBiDE), or the "
          "fraction NEAREST_BEST to the best individual (LSHADE-cnEpSin).",
          options=("ALL", "BEST", "NEAREST_BEST"), group="modules",
          active_when=(Condition("eigen_crossover", (True,)),), references=("wang2014", "awad2017")),
    Param("eigen_crossover_subset_size", "crossover", "float",
          "Size of the eigen_crossover_subset as a fraction of λ: max(2, round(size·λ)) individuals.",
          default=0.5, valid=(0.0, 1.0), tune=(0.1, 1.0), group="module_params",
          active_when=(Condition("eigen_crossover_subset", ("BEST", "NEAREST_BEST")),),
          references=("wang2014", "awad2017")),

    # ---- bound correction ---------------------------------------------------
    Param("bound_correction", "bound_correction", "categorical",
          "Repair of out-of-bounds coordinates of trial vectors.",
          options=("SATURATE", "NONE", "UNIF_RESAMPLE", "COTN", "TOROIDAL", "MIRROR",
                   "HVB", "EXPC_TARGET", "EXPC_CENTER", "EXPS"),
          group="modules", references=("biedrzycki2019", "kononova2022", "vermetten2023")),
    Param("hvb_alpha", "bound_correction", "float",
          "HVB: weight of the violated bound; y' = α·b + (1 − α)·y_target (KI-34).",
          default=0.5, valid=(0.0, 1.0), tune=(0.05, 0.95), group="module_params",
          active_when=(Condition("bound_correction", ("HVB",)),)),

    # ---- F / CR -------------------------------------------------------------
    Param("F0", "adaptation", "float",
          "Initial scale factor; also the initial SHADE F memory value.",
          default=0.5, valid=(0.0, None), tune=(0.1, 1.5), group="initial_FCR", replaces="F (array)",
          references=("storn1997",)),
    Param("CR0", "adaptation", "float",
          "Initial crossover rate; also the initial SHADE CR memory value.",
          default=0.9, valid=(0.0, 1.0), tune=(0.0, 1.0), group="initial_FCR", replaces="CR (array; default was 0.5)",
          active_when=(_USES_CR,), references=("storn1997",)),
    Param("adaptation_method_F", "adaptation", "categorical",
          "Adaptation of F. SHADE: success-history memory, Cauchy draws around a random slot, Lehmer-mean "
          "update (also accepted as LSHADE, which adapts F the same way). SHADE_MODIFIED: as SHADE, but drawn "
          "around the mean of all slots. JDE: self-adaptive per individual. SUCCESS_RATE: "
          "F ~ N(0.4 + 0.25·tanh(5·SR), 0.02) in [0, 1], SR = share of selected trials in the last "
          "generation (L-SRTDE).",
          options=("NONE", "SHADE", "SHADE_MODIFIED", "JDE", "SUCCESS_RATE"), group="modules",
          references=("tanabe2013", "brest2006")),
    Param("adaptation_method_CR", "adaptation", "categorical",
          "Adaptation of CR. SHADE: success-history memory, normal draws around a random slot, weighted "
          "arithmetic-mean update. LSHADE: as SHADE with a Lehmer-mean update and L-SHADE's terminal value "
          "(see memory_terminal_CR). JDE: self-adaptive per individual.",
          options=("NONE", "SHADE", "LSHADE", "JDE"), group="modules", active_when=(_USES_CR,),
          references=("tanabe2013", "tanabe2014", "brest2006")),
    Param("memory_size", "adaptation", "int", "Number of SHADE memory slots H (D-D4).",
          default=6, valid=(1, None), tune=lambda d: (1, max(100, 20 * d)), log=True,
          tune_doc="[1, max(100, 20d)] (NL-SHADE-RSP: 20d)", group="module_params",
          active_when=(Condition("adaptation_method_F", _ADAPT_SHADE_F),
                       Condition("adaptation_method_CR", _ADAPT_SHADE_CR)),
          replaces="memory_size (default was 100)", references=("tanabe2013", "tanabe2014")),
    Param("shade_scale_F", "adaptation", "float", "Scale of the Cauchy distribution for F (KI-34).",
          default=0.1, valid=(0.0, None), tune=(0.01, 0.5), log=True, group="module_params",
          active_when=(Condition("adaptation_method_F", _ADAPT_SHADE_F),), references=("tanabe2013",)),
    Param("shade_scale_CR", "adaptation", "float", "Standard deviation of the normal distribution for CR (KI-34).",
          default=0.1, valid=(0.0, None), tune=(0.01, 0.5), log=True, group="module_params",
          active_when=(Condition("adaptation_method_CR", _ADAPT_SHADE_CR),), references=("tanabe2013",)),
    Param("shade_F_redraw", "adaptation", "categorical",
          "SHADE F ≤ 0 is redrawn with a NEW_SLOT (the SHADE paper's text) or from the SAME_SLOT "
          "(the original codes of L-SHADE, iL-SHADE and jSO; KI-50).",
          options=("NEW_SLOT", "SAME_SLOT"), group="modules",
          active_when=(Condition("adaptation_method_F", ("SHADE",)),), references=("tanabe2013", "tanabe2014"),
          fidelity="the L-SHADE, iL-SHADE and jSO codes"),
    Param("memory_weights", "adaptation", "categorical",
          "Weights of the successful values in the memory update: the fitness IMPROVEMENT (SHADE), the "
          "DISTANCE between trial and parent (DISH), or EQUAL weights (JADE's unweighted means).",
          options=("IMPROVEMENT", "DISTANCE", "EQUAL"), group="modules",
          active_when=(Condition("adaptation_method_F", _ADAPT_SHADE_F),
                       Condition("adaptation_method_CR", _ADAPT_SHADE_CR)),
          references=("tanabe2013",)),
    Param("memory_learning_rate", "adaptation", "float",
          "Memory update M ← (1 − c)·M + c·new: 1 replaces the value (SHADE), 0.5 averages it with the old "
          "one (iL-SHADE, jSO), 0.1 is JADE's smoothing.",
          default=1.0, valid=(0.0, 1.0), tune=(0.05, 1.0), group="module_params",
          active_when=(Condition("adaptation_method_F", _ADAPT_SHADE_F),
                       Condition("adaptation_method_CR", _ADAPT_SHADE_CR)),
          references=("zhang2009", "brest2016", "brest2017")),
    Param("memory_fixed_slot", "adaptation", "categorical",
          "A slot that always gives F = CR = 0.9: NONE, the LAST of the H slots (iL-SHADE, jSO), or an EXTRA "
          "slot drawn like the others, H + 1 in all (LSHADE-RSP).",
          options=("NONE", "LAST", "EXTRA"), group="modules",
          active_when=(Condition("adaptation_method_F", _ADAPT_SHADE_F),
                       Condition("adaptation_method_CR", _ADAPT_SHADE_CR)),
          references=("brest2016", "brest2017")),
    Param("memory_CR_record", "adaptation", "categorical",
          "CR value a successful trial contributes to the memory: the SAMPLED CR, or the ACTUAL fraction of "
          "coordinates taken from the donor (L-SRTDE).",
          options=("SAMPLED", "ACTUAL"), group="modules",
          active_when=(Condition("adaptation_method_CR", _ADAPT_SHADE_CR),), references=("stanovov2024",)),
    Param("memory_terminal_CR", "adaptation", "categorical",
          "L-SHADE's terminal CR value: STICKY (the paper; a terminal slot stays terminal) or NUMERIC "
          "(the codes of L-SHADE, iL-SHADE and jSO: the value −1, smoothed and overwritten like any other), "
          "or RESET (NL-SHADE-RSP code: no terminal value; a record whose weighted CR sum is at most 1e-6 gives 0.5).",
          options=("STICKY", "NUMERIC", "RESET"), group="modules",
          active_when=(Condition("adaptation_method_CR", ("LSHADE",)),),
          references=("tanabe2014", "brest2016", "brest2017", "stanovov2021"),
          fidelity="the L-SHADE, iL-SHADE and jSO codes (NUMERIC) and the NL-SHADE-RSP code (RESET)"),
    Param("memory_no_success", "adaptation", "categorical",
          "Memory update in a generation without successful trials: KEEP the slot, or RESET it to F = CR = 0.5 "
          "without advancing (NL-SHADE-RSP code).",
          options=("KEEP", "RESET"), group="modules",
          active_when=(Condition("adaptation_method_F", _ADAPT_SHADE_F),
                       Condition("adaptation_method_CR", _ADAPT_SHADE_CR)),
          references=("stanovov2021",),
          fidelity="the NL-SHADE-RSP code"),
    Param("memory_F_record", "adaptation", "categorical",
          "F value a successful trial contributes to the memory: its SAMPLED F, or for every success the "
          "untruncated F drawn LAST in the generation (the NL-SHADE-RSP code, KI-54).",
          options=("SAMPLED", "LAST"), group="modules",
          active_when=(Condition("adaptation_method_F", ("SHADE",)),), references=("stanovov2021",),
          fidelity="the NL-SHADE-RSP code"),
    Param("CR_sorting", "adaptation", "bool",
          "Crossover-rate sorting: the CRs drawn in a generation are sorted and assigned by fitness rank, the "
          "smallest to the best individual (NL-SHADE-RSP, NL-SHADE-LBC).",
          default=False, group="modules",
          active_when=(Condition("adaptation_method_CR", _ADAPT_SHADE_CR),),
          references=("stanovov2021", "stanovov2023")),
    Param("jde_tau_F", "adaptation", "float", "jDE: probability of regenerating F (KI-34).",
          default=0.1, valid=(0.0, 1.0), tune=(0.01, 0.5), group="module_params",
          active_when=(Condition("adaptation_method_F", ("JDE",)),), references=("brest2006",)),
    Param("jde_F_lower", "adaptation", "float", "jDE: new F = jde_F_lower + U(0,1)·jde_F_width (KI-34).",
          default=0.1, valid=(0.0, None), tune=(0.0, 0.5), group="module_params",
          active_when=(Condition("adaptation_method_F", ("JDE",)),), references=("brest2006",)),
    Param("jde_F_width", "adaptation", "float", "jDE: width of the F range (KI-34).",
          default=0.9, valid=(0.0, None), tune=(0.1, 1.5), group="module_params",
          active_when=(Condition("adaptation_method_F", ("JDE",)),), references=("brest2006",)),
    Param("jde_tau_CR", "adaptation", "float", "jDE: probability of regenerating CR (KI-34).",
          default=0.1, valid=(0.0, 1.0), tune=(0.01, 0.5), group="module_params",
          active_when=(Condition("adaptation_method_CR", ("JDE",)),), references=("brest2006",)),
    Param("parameter_caps", "adaptation", "categorical",
          "Limits on the used F and CR by budget progress t. JSO: CR ≥ 0.7 (t < 0.25), CR ≥ 0.6 (t < 0.5), "
          "F ≤ 0.7 (t < 0.6). ILSHADE: CR ≥ 0.5 (t < 0.25), CR ≥ 0.25 (t < 0.5); F ≤ 0.7 (t < 0.25), "
          "F ≤ 0.8 (t < 0.5), F ≤ 0.9 (t < 0.75).",
          options=("NONE", "JSO", "ILSHADE"), group="modules",
          references=("brest2017", "brest2016")),

    # ---- oppositional generation -------------------------------------------
    Param("oppositional_generation", "oppositional_generation", "bool",
          "Generation jumping: with probability jump_rate, add opposite points and keep the best λ (D-D11).",
          default=False, group="modules", replaces="oppositional_generation_probability > 0",
          references=("rahnamayan2008",)),
    Param("oppositional_jump_rate", "oppositional_generation", "float", "Probability of a jump per generation.",
          default=0.3, valid=(0.0, 1.0), tune=(0.05, 0.6), group="module_params",
          active_when=(Condition("oppositional_generation", (True,)),),
          replaces="oppositional_generation_probability", references=("rahnamayan2008",)),

    # ---- operator ensemble (not in the ConfigSpace) ---------------------------
    Param("ensemble", "ensemble", "list",
          "Operator ensemble: a list of at least 2 arms, each a dict of mutation, crossover and (unless "
          "ensemble_shared_FCR) F/CR settings that differ from the run's. Each generation every individual "
          "gets an arm.",
          default_doc="none (one operator configuration for everyone)", references=("qin2009", "wu2016", "sallam2020")),
    Param("ensemble_assignment", "ensemble", "categorical",
          "How the individuals get their arm each generation: one draw per individual (ROULETTE, IMODE), "
          "stochastic universal sampling (SUS, SaDE), or groups whose sizes follow the shares (SHARES, MPEDE).",
          options=("ROULETTE", "SUS", "SHARES"), references=("sallam2020", "qin2009", "wu2016")),
    Param("ensemble_credit", "ensemble", "categorical",
          "How the arms' shares follow their results: success rate over a window (SUCCESS_RATE, SaDE), mean "
          "relative improvement (IMPROVEMENT, IMODE), a periodic reward share for the best arm (REWARD, MPEDE), "
          "or fixed equal shares (NONE).",
          options=("SUCCESS_RATE", "IMPROVEMENT", "REWARD", "NONE"), references=("qin2009", "sallam2020", "wu2016")),
    Param("ensemble_shared_FCR", "ensemble", "bool",
          "The arms share the run's F/CR control and memory (IMODE); otherwise each arm has its own (SaDE, MPEDE).",
          default=False, references=("sallam2020", "qin2009", "wu2016")),
    Param("ensemble_window", "ensemble", "int",
          "Credit window in generations: SUCCESS_RATE's learning period, IMPROVEMENT's averaging window, "
          "REWARD's period.",
          default_doc="SUCCESS_RATE 50, IMPROVEMENT 1, REWARD 20 (the authors' code)", valid=(1, None),
          active_when=(_CREDIT,), references=("qin2009", "sallam2020", "wu2016")),
    Param("ensemble_floor", "ensemble", "float",
          "Minimum of the credit: added to every success rate (SUCCESS_RATE), lower clip of the probabilities, "
          "upper clip 1 - floor (IMPROVEMENT), share every arm keeps (REWARD).",
          default_doc="SUCCESS_RATE 0.01, IMPROVEMENT 0.1, REWARD 0.2 (the authors' code)", valid=(0.0, 1.0),
          active_when=(_CREDIT,), references=("qin2009", "sallam2020", "wu2016")),
)

BY_NAME: Mapping[str, Param] = {p.name: p for p in PARAMS}

#: Deprecated setting names (still accepted, with a FutureWarning): old name -> (new name,
#: conversion of the old value, or None to keep it). A conversion may return None: then the old
#: value means "leave the new setting at its default".
DEPRECATED_NAMES: Mapping[str, tuple[str, Callable[[Any], Any] | None]] = {
    "eigenvalue_crossover": ("eigen_crossover", None),
    "use_jso_caps": ("parameter_caps", lambda on: "JSO" if on else None),
}

#: Alternative spellings of options, accepted without a warning: (setting, alias) -> option.
OPTION_ALIASES: Mapping[tuple[str, str], str] = {
    ("adaptation_method_F", "LSHADE"): "SHADE",  # L-SHADE's F adaptation is SHADE's
}

#: References for individual options of a categorical setting, in addition to
#: the setting's own ``references``. An empty tuple means "defined by modde".
OPTION_REFERENCES: Mapping[tuple[str, str], tuple[str, ...]] = {
    ("bound_correction", "SATURATE"): ("caraffini2019",),
    ("bound_correction", "UNIF_RESAMPLE"): ("vermetten2022c",),
    ("bound_correction", "COTN"): ("caraffini2019",),
    ("bound_correction", "TOROIDAL"): ("caraffini2019",),
    ("bound_correction", "MIRROR"): ("kononova2020a", "kononova2020b"),
    ("bound_correction", "HVB"): ("kononova2022", "tanabe2013", "biedrzycki2019"),
    ("bound_correction", "EXPC_TARGET"): ("alvarezbenitez2005", "padhye2015"),
    ("bound_correction", "EXPC_CENTER"): (),  # modde variant of EXPC_TARGET with the centre as reference
    ("bound_correction", "EXPS"): ("padhye2015",),
    ("archive_content", "PARENTS"): ("zhang2009", "tanabe2013", "tanabe2014"),
    ("archive_content", "TRIALS"): ("tanabe2014",),  # the code of the L-SHADE paper, not its text (D-D15)
    ("pbest_sampling", "LINEAR"): ("brest2016", "brest2017"),
    ("pbest_sampling", "SUCCESS_RATE"): ("stanovov2024",),
    ("donor_selection", "LINEAR_RANK"): ("stanovov2018",),
    ("donor_selection", "EXP_RANK"): ("stanovov2021", "stanovov2024"),
    ("adaptation_method_F", "SUCCESS_RATE"): ("stanovov2024",),
    ("memory_fixed_slot", "EXTRA"): ("stanovov2018",),
    ("crossover", "BIN_EXP"): ("stanovov2021",),
    ("crossover_bin_CR", "RAMP"): ("stanovov2021",),
    ("eigen_crossover_subset", "BEST"): ("wang2014",),
    ("eigen_crossover_subset", "NEAREST_BEST"): ("awad2017",),
    ("memory_fixed_slot", "LAST"): ("brest2016", "brest2017"),
    ("population_reduction", "NONLINEAR"): ("stanovov2021",),
    ("shade_F_redraw", "SAME_SLOT"): ("tanabe2014", "brest2016", "brest2017"),  # their code (KI-50)
    ("memory_weights", "DISTANCE"): ("viktorin2019",),
    ("memory_weights", "EQUAL"): ("zhang2009",),
    ("memory_terminal_CR", "NUMERIC"): ("tanabe2014", "brest2016", "brest2017"),  # their code
}

# --------------------------------------------------------------------------- derived rules


def n_parents_needed(settings: Mapping[str, Any]) -> int:
    """Distinct population members (besides the target) the mutation needs.

    Worst case: the archive term's second vector may have to come from P (the
    archive starts empty), so it counts like a normal difference vector.
    """
    get = lambda k: settings.get(k, BY_NAME[k].default_for(1) if BY_NAME[k].default is not None
                                 else BY_NAME[k].options[0])
    n = 2 * int(get("mutation_n_comps"))
    n += get("mutation_base") == "RAND"
    n += get("mutation_reference") == "RAND"
    return n


def derive_defaults(settings: Mapping[str, Any]) -> dict[str, Any]:
    """DERIVED defaults (provenance ``DERIVED``) for the given settings."""
    lambda0 = settings.get("lambda0")
    lambda_min = max(4, n_parents_needed(settings) + 1)
    if lambda0 is not None:
        lambda_min = min(int(lambda0), lambda_min)  # a derived value never exceeds lambda0
    pbest_rate = settings.get("pbest_rate", BY_NAME["pbest_rate"].default)
    return {"lambda_min": lambda_min, "pbest_rate_end": float(pbest_rate) / 2}


def is_active(param: Param, settings: Mapping[str, Any]) -> bool:
    """Whether ``param`` is active given (complete) module settings."""
    if not param.active_when:
        return True
    for c in param.active_when:
        if c.parent in settings and settings[c.parent] in c.values and is_active(BY_NAME[c.parent], settings):
            return True
    return False


def _options_text(values: tuple) -> str:
    return " or ".join(str(v) for v in values)


def inactive_reason(param: Param, settings: Mapping[str, Any]) -> str:
    """Why ``param`` is inactive with ``settings`` (complete, registry names), e.g.
    "pbest_sampling = FIXED or LINEAR (here: RANDOM)". Conditions of a parent that is itself
    inactive are explained too ("..., which needs mutation_reference = PBEST (here: RAND)")."""
    parts = []
    for c in param.active_when:
        here = settings.get(c.parent)
        if here in c.values:  # the value fits, but the parent setting is unused itself
            parts.append(f"{c.parent} = {_options_text(c.values)}, which needs "
                         f"{inactive_reason(BY_NAME[c.parent], settings)}")
        else:
            parts.append(f"{c.parent} = {_options_text(c.values)} (here: {here})")
    return ", or ".join(parts)


def module_defaults(dim: int) -> dict[str, Any]:
    """Default value of every module and tunable parameter (the classic DE, D-D2)."""
    out = {}
    for p in PARAMS:
        if p.is_module:
            out[p.name] = p.options[0] if p.kind == "categorical" else p.default
        elif p.tune is not None or p.name == "mutation_n_comps":
            out[p.name] = p.default_for(dim)
    return out

# --------------------------------------------------------------------------- presets (D-D2)


@dataclass(frozen=True)
class Preset:
    name: str
    doc: str
    settings: Callable[[int], dict]  # dim -> non-default settings
    exact: bool = True  # False: approximation, some components of the paper are missing
    references: tuple[str, ...] = ()
    notes: str = ""
    #: What the preset follows: "paper", "code" (the authors' code) or "approximation".
    source: str = "paper"
    #: Non-empty: the preset is deprecated (FutureWarning when used, hidden from listings).
    deprecated: str = ""


def _jso_lambda(d: int) -> int:
    return max(7, round(25 * math.log(d) * math.sqrt(d))) if d > 1 else 7


def _rsp_lambda(d: int) -> int:
    return int(75 * d ** (2 / 3))  # LSHADE-RSP code: truncated


PRESETS: Mapping[str, Preset] = {
    p.name: p
    for p in (
        Preset("DE", "Classic DE/rand/1/bin (the default).", lambda d: {}, references=("storn1997",)),
        Preset("DE/best/1/bin", "Best base vector.", lambda d: {"mutation_base": "BEST"},
               references=("storn1997",)),
        Preset("DE/rand/2/bin", "Two difference vectors.", lambda d: {"mutation_n_comps": 2},
               references=("storn1997",)),
        Preset("DE/current-to-best/1/bin", "Target base, '-to-best' term.",
               lambda d: {"mutation_base": "TARGET", "mutation_reference": "BEST"},
               references=("storn1997",)),
        Preset("jDE", "Self-adaptive F and CR.",
               lambda d: {"lambda0": 100, "adaptation_method_F": "JDE", "adaptation_method_CR": "JDE"},
               references=("brest2006",),
               notes="Bound handling not specified in the paper; uses the default (SATURATE)."),
        Preset("ODE", "Opposition-based DE: opposite initialisation + generation jumping.",
               lambda d: {"lambda0": 100, "oppositional_initialization": "OPPOSITE",
                          "oppositional_generation": True},
               references=("rahnamayan2008",)),
        Preset("SHADE", "Success-history based adaptation, current-to-pbest/1 with archive.",
               lambda d: {"lambda0": 100, "mutation_base": "TARGET", "mutation_reference": "PBEST",
                          "pbest_sampling": "RANDOM", "use_archive": True, "archive_rate": 1.0,
                          "adaptation_method_F": "SHADE", "adaptation_method_CR": "SHADE",
                          "memory_size": 100, "F0": 0.5, "CR0": 0.5, "bound_correction": "HVB"},
               references=("tanabe2013",)),
        Preset("L-SHADE", "SHADE with linear population size reduction (paper-accurate, D-D10).",
               lambda d: {"lambda0": round(18 * d), "population_reduction": "LINEAR", "lambda_min": 4,
                          "mutation_base": "TARGET", "mutation_reference": "PBEST",
                          "pbest_sampling": "FIXED", "pbest_rate": 0.11,
                          "use_archive": True, "archive_rate": 2.6,
                          "adaptation_method_F": "SHADE", "adaptation_method_CR": "LSHADE",
                          "memory_size": 6, "F0": 0.5, "CR0": 0.5, "bound_correction": "HVB"},
               references=("tanabe2014",),
               notes="As in the paper. The authors' code, which produced the published CEC 2014 results, "
                     "differs in three details; add archive_content=\"TRIALS\" (it archives the successful "
                     "trials), shade_F_redraw=\"SAME_SLOT\" and memory_terminal_CR=\"NUMERIC\" to reproduce it. "
                     "The archive is the difference that matters: with it alone, modde reproduces the published "
                     "runs (see Validation)."),
        Preset("JADE", "Adaptive DE with current-to-pbest/1, an archive and smoothed parameter means.",
               lambda d: {"lambda0": 100, "mutation_base": "TARGET", "mutation_reference": "PBEST",
                          "pbest_sampling": "FIXED", "pbest_rate": 0.05, "use_archive": True,
                          "archive_rate": 1.0, "adaptation_method_F": "SHADE",
                          "adaptation_method_CR": "SHADE", "memory_size": 1, "F0": 0.5, "CR0": 0.5,
                          "memory_weights": "EQUAL", "memory_learning_rate": 0.1,
                          "bound_correction": "HVB"},
               references=("zhang2009",),
               notes="From the paper (no original code is available): μ_F (Lehmer mean) and μ_CR "
                     "(arithmetic mean) of the successful values, smoothed with c = 0.1; p = 0.05; "
                     "archive of replaced parents of size NP. λ0 = 100 for every dimension."),
        Preset("iL-SHADE", "L-SHADE with a fixed memory slot, averaged memory updates and parameter caps.",
               lambda d: {"lambda0": 12 * d, "population_reduction": "LINEAR", "lambda_min": 4,
                          "mutation_base": "TARGET", "mutation_reference": "PBEST",
                          "pbest_sampling": "LINEAR", "pbest_rate": 0.2, "pbest_rate_end": 0.1,
                          "pbest_exclude_target": True,
                          "use_archive": True, "archive_rate": 2.6, "archive_content": "TRIALS",
                          "adaptation_method_F": "SHADE", "adaptation_method_CR": "LSHADE",
                          "memory_size": 6, "F0": 0.5, "CR0": 0.8, "memory_fixed_slot": "LAST",
                          "memory_learning_rate": 0.5, "memory_terminal_CR": "NUMERIC",
                          "shade_F_redraw": "SAME_SLOT", "parameter_caps": "ILSHADE",
                          "bound_correction": "HVB"},
               references=("brest2016",),
               notes="From the authors' CEC 2016 code: archive of successful trials (as in the L-SHADE code), "
                     "p from 0.2 to 0.1, memory initialised to F 0.5 / CR 0.8 with the last of 6 slots fixed "
                     "at 0.9, new memory values averaged with the old (c = 0.5), F redrawn from the same slot.",
               source="code"),
        Preset("jSO", "iL-SHADE with weighted F on the p-best term and jSO's parameter settings.",
               lambda d: {"lambda0": _jso_lambda(d), "population_reduction": "LINEAR", "lambda_min": 4,
                          "mutation_base": "TARGET", "mutation_reference": "PBEST",
                          "pbest_sampling": "LINEAR", "pbest_rate": 0.25, "pbest_rate_end": 0.125,
                          "pbest_exclude_target": True, "mutation_use_weighted_F": True,
                          "use_archive": True, "archive_rate": 1.0,
                          "adaptation_method_F": "SHADE", "adaptation_method_CR": "LSHADE",
                          "memory_size": 5, "F0": 0.3, "CR0": 0.8, "memory_fixed_slot": "LAST",
                          "memory_learning_rate": 0.5, "memory_terminal_CR": "NUMERIC",
                          "shade_F_redraw": "SAME_SLOT", "parameter_caps": "JSO",
                          "bound_correction": "HVB"},
               references=("brest2017",),
               notes="From the authors' CEC 2017 code: λ0 = round(25·ln(d)·√d) (at least 7), p from 0.25 to "
                     "0.125, pbest ≠ target in the first half, memory F 0.3 / CR 0.8 with the last of 5 slots "
                     "fixed at 0.9, new memory values averaged with the old (c = 0.5), the code's terminal CR "
                     "value, archive of replaced parents.",
               source="code"),
        Preset("DISH", "jSO with distance-based weights in the memory update.",
               lambda d: {**PRESETS["jSO"].settings(d), "memory_weights": "DISTANCE"},
               exact=False, references=("viktorin2019", "brest2017"),
               notes="No original code is available, and the paper's pseudo-code and text differ from jSO's "
                     "code in details (initial M_F, p). This preset is modde's jSO with the paper's distance "
                     "weights.",
               source="approximation"),
        Preset("LSHADE-RSP", "jSO with rank-based selection of the difference-vector members and an increasing p.",
               lambda d: {"lambda0": _rsp_lambda(d), "population_reduction": "LINEAR", "lambda_min": 4,
                          "mutation_base": "TARGET", "mutation_reference": "PBEST",
                          "pbest_sampling": "LINEAR", "pbest_rate": 0.085, "pbest_rate_end": 0.17,
                          "pbest_exclude_target": True, "mutation_use_weighted_F": True,
                          "donor_selection": "LINEAR_RANK", "donor_selection_roles": "BOTH",
                          "use_archive": True, "archive_rate": 1.0,
                          "adaptation_method_F": "SHADE", "adaptation_method_CR": "LSHADE",
                          "memory_size": 5, "F0": 0.3, "CR0": 0.8, "memory_fixed_slot": "EXTRA",
                          "memory_learning_rate": 0.5, "memory_terminal_CR": "STICKY",
                          "shade_F_redraw": "SAME_SLOT", "parameter_caps": "JSO",
                          "bound_correction": "HVB"},
               references=("stanovov2018",),
               notes="From the authors' CEC 2018 code: λ0 = ⌊75·d^(2/3)⌋, p from 0.085 to 0.17, x_r1 and x_r2 "
                     "drawn with weights proportional to λ − rank (x_r2 from the archive with probability "
                     "|A|/(|A| + λ)), 5 memory slots plus an extra slot fixed at 0.9, a terminal CR slot that "
                     "stays terminal, otherwise as jSO. Differences: in the code x_r1 and x_r2 may equal the "
                     "target, and the archive capacity shrinks as A·(λ0 − λmin)·(1 − t) instead of A·λ.",
               source="code"),
        Preset("NL-SHADE-RSP", "Non-linear population reduction, rank-based x_r2, adaptive archive probability "
               "and a binomial/exponential crossover mix (CEC 2021 winner).",
               lambda d: {"lambda0": 30 * d, "population_reduction": "NONLINEAR", "lambda_min": 4,
                          "mutation_base": "TARGET", "mutation_reference": "PBEST",
                          "pbest_sampling": "LINEAR", "pbest_rate": 0.2, "pbest_rate_end": 0.4,
                          "pbest_exclude_target": True, "pbest_exclude_until": 1.0,
                          "donor_selection": "EXP_RANK", "donor_selection_roles": "R2", "donor_selection_pressure": 1.0,
                          "use_archive": True, "archive_rate": 2.1, "archive_selection": "ADAPTIVE",
                          "crossover": "BIN_EXP", "crossover_exp_prob": 0.5, "crossover_bin_CR": "RAMP",
                          "crossover_exp_wrap": False,
                          "adaptation_method_F": "SHADE", "adaptation_method_CR": "LSHADE",
                          "memory_size": 20 * d, "F0": 0.2, "CR0": 0.2, "shade_F_redraw": "SAME_SLOT",
                          "memory_terminal_CR": "RESET", "memory_no_success": "RESET", "memory_F_record": "LAST",
                          "CR_sorting": True, "bound_correction": "UNIF_RESAMPLE"},
               references=("stanovov2021",),
               notes="From the authors' CEC 2021 code: λ0 = 30d shrinking non-linearly to 4, p from 0.2 to 0.4, "
                     "p-best != target throughout, x_r2 by exponential rank (pressure 1) or from the archive "
                     "(capacity 2.1·λ) with the adaptive probability p_A, binomial or exponential crossover once "
                     "per generation (binomial CR 0 until half the budget, then 2t − 1; exponential without "
                     "wrapping), sorted CRs, 20d memory slots starting at 0.2, weighted Lehmer means for F and "
                     "CR, a slot set to 0.5 in a generation without successes, the code's recorded F (the last F "
                     "drawn, for every success, KI-54), uniform resampling of violated coordinates. Differences: "
                     "in the code x_r1 may equal the target; the p-best pool is ⌊p·λ⌋ (modde: round), the "
                     "archive shrinks by dropping its last members (modde: random members), p_A divides by "
                     "f_parent (modde: |f_parent|, equal for f > 0), and the binomial CR ramp is recomputed "
                     "before each trial (modde: once per generation).",
               source="code"),
        Preset("L-SRTDE-like", "Success-rate based F and p with exponential rank selection (single population).",
               lambda d: {"lambda0": 20 * d, "population_reduction": "LINEAR", "lambda_min": 4,
                          "mutation_base": "TARGET", "mutation_reference": "PBEST",
                          "pbest_sampling": "SUCCESS_RATE", "pbest_sr_rate": 0.7, "pbest_sr_decay": 7.0,
                          "pbest_exclude_target": True,
                          "donor_selection": "EXP_RANK", "donor_selection_roles": "R1", "donor_selection_pressure": 3.0,
                          "adaptation_method_F": "SUCCESS_RATE", "adaptation_method_CR": "LSHADE",
                          "memory_size": 5, "CR0": 1.0, "shade_scale_CR": 0.05,
                          "memory_learning_rate": 0.5, "memory_CR_record": "ACTUAL",
                          "bound_correction": "UNIF_RESAMPLE"},
               exact=False, references=("stanovov2024",),
               notes="Components from the authors' CEC 2024 code: λ0 = 20d, F ~ N(0.4 + 0.25·tanh(5·SR), 0.02), "
                     "p = 0.7·exp(−7·SR), x_r1 by exponential rank (pressure 3), CR memory (5 slots, initial 1, "
                     "σ = 0.05, c = 0.5) learning the actual crossover fraction, uniform resampling of violated "
                     "coordinates. Missing: L-SRTDE replaces members of a separate 'front' population in turn "
                     "with successful trials, draws targets at random and takes p-best and x_r2 from the "
                     "population of newest successful trials. modde keeps one population with one-to-one "
                     "selection (out of scope, D-F4).",
               source="approximation"),
        Preset("JADE-like", "Approximation of JADE with the available modules.",
               lambda d: {"lambda0": 100, "mutation_base": "TARGET", "mutation_reference": "PBEST",
                          "pbest_sampling": "FIXED", "pbest_rate": 0.05, "use_archive": True,
                          "archive_rate": 1.0, "adaptation_method_F": "SHADE",
                          "adaptation_method_CR": "SHADE", "memory_size": 1, "F0": 0.5, "CR0": 0.5,
                          "bound_correction": "HVB"},
               exact=False, references=("zhang2009",),
               notes="Superseded by the JADE preset (kept for compatibility): a 1-slot SHADE memory with "
                     "improvement weights that replaces instead of smoothing.",
               source="approximation", deprecated="use the JADE preset"),
        Preset("jSO-like", "Approximation of jSO with the available modules.",
               lambda d: {"lambda0": _jso_lambda(d), "population_reduction": "LINEAR", "lambda_min": 4,
                          "mutation_base": "TARGET", "mutation_reference": "PBEST",
                          "pbest_sampling": "FIXED", "pbest_rate": 0.17,
                          "mutation_use_weighted_F": True, "use_archive": True, "archive_rate": 1.0,
                          "adaptation_method_F": "SHADE", "adaptation_method_CR": "LSHADE",
                          "memory_size": 5, "F0": 0.3, "CR0": 0.8, "parameter_caps": "JSO",
                          "bound_correction": "HVB"},
               exact=False, references=("brest2017",),
               notes="Superseded by the jSO preset (kept for compatibility). Lacks jSO's decreasing p "
                     "(approximated by its mean 0.17), the fixed memory slot, the averaged memory update and "
                     "pbest ≠ target in the first half.",
               source="approximation", deprecated="use the jSO preset"),
    )
}

# --------------------------------------------------------------------------- ConfigSpace


def _option_weights(name: str, options: tuple, priors: Mapping | None) -> list[float] | None:
    """Relative sampling weights of the options of one categorical (None: uniform, D-F7)."""
    if not priors:
        return None
    weights = [float(priors.get((name, o), 1.0)) for o in options]
    for o, w in zip(options, weights):
        if not (w > 0 and math.isfinite(w)):
            raise ValueError(f"prior weight of {name}={o!r} must be positive and finite, got {w}")
    return None if all(w == 1.0 for w in weights) else weights


def _build_configspace(dim: int, groups: tuple[str, ...] = GROUPS, priors: Mapping | None = None,
                       meta: Mapping | None = None, names: tuple[str, ...] | None = None):
    """Build the ConfigSpace from the registry (prototype of ``get_configspace``).

    ``priors`` maps ``(setting, option)`` to a relative sampling weight of that option
    (missing: 1); ``None`` samples every option uniformly (D-F7). ``names`` restricts the
    space to these settings (``SIMPLIFIED``). Every hyperparameter carries its module and
    short description (``hp.meta``); the space carries the modules' descriptions.
    """
    from ConfigSpace import (Categorical, ConfigurationSpace, EqualsCondition, Float,
                             InCondition, Integer, OrConjunction)

    if priors:
        known = {(p.name, o) for p in PARAMS if p.kind == "categorical" for o in p.options}
        known |= {(p.name, v) for p in PARAMS if p.kind == "bool" for v in (False, True)}
        unknown = sorted(str(k) for k in priors if k not in known)
        if unknown:
            raise ValueError(f"priors for unknown module options: {', '.join(unknown)}")
    selected = [p for p in PARAMS if p.group is not None and p.group in groups
                and (p.is_module or p.tune is not None) and (names is None or p.name in names)]
    categories = [c for c in CATEGORY_TITLES if any(p.category == c for p in selected)]
    space_meta = {"modde_space": "full" if names is None else "simplified",
                  "modde_modules": {c: {"title": CATEGORY_TITLES[c], "info": MODULE_INFO[c]}
                                    for c in categories}}
    space_meta.update(meta or {})
    cs = ConfigurationSpace(meta=space_meta)
    included = []
    hp: Any
    for p in selected:
        hp_meta = {"module": p.category, "info": p.info}
        if p.kind == "categorical":
            hp = Categorical(p.name, p.options, default=p.options[0],
                             weights=_option_weights(p.name, p.options, priors), meta=hp_meta)
        elif p.kind == "bool":
            values = (p.default, not p.default)
            hp = Categorical(p.name, values, default=p.default, weights=_option_weights(p.name, values, priors),
                             meta=hp_meta)
        elif p.kind == "int":
            hp = Integer(p.name, p.tune_for(dim), default=p.default_for(dim), log=p.log, meta=hp_meta)
        else:
            hp = Float(p.name, p.tune_for(dim), default=float(p.default_for(dim)), log=p.log, meta=hp_meta)
        cs.add(hp)
        included.append(p)

    for p in included:
        conds: list[Any] = []
        for c in p.active_when:
            if c.parent not in cs:
                continue
            parent = cs[c.parent]
            if len(c.values) == 1:
                conds.append(EqualsCondition(cs[p.name], parent, c.values[0]))
            else:
                conds.append(InCondition(cs[p.name], parent, list(c.values)))
        if len(conds) == 1:
            cs.add(conds[0])
        elif len(conds) > 1:
            cs.add(OrConjunction(*conds))
    return cs


def _preset_configuration(name: str, dim: int, cs=None):
    """A preset as a ``Configuration`` of ``_build_configspace(dim)`` (D-D2)."""
    from ConfigSpace.util import deactivate_inactive_hyperparameters

    cs = cs or _build_configspace(dim)
    values = {hp.name: hp.default_value for hp in cs.values()}
    values.update({k: v for k, v in PRESETS[name].settings(dim).items() if k in values})
    return deactivate_inactive_hyperparameters(values, cs)
