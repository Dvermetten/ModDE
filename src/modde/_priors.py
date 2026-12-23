"""Prior weights of module options for the configuration space (D-F7).

``OPTION_PRIORS[(setting, option)]`` is the relative sampling weight of one option of a
categorical (or boolean) module; options that are not listed have weight 1. The weights are
used only when the configuration space is built with priors
(``modde.get_configspace(dim, priors=True)``); the default space samples every option uniformly.

The table is derived from data (D-F7): a study that samples configurations uniformly from the
whole space, runs them on benchmark problems, and measures how much more often each option
appears among the best configurations (the top 10 % of a function and dimension) than it was
sampled. An option that is clearly over-represented on some function (×1.25 or more, averaged
over its dimensions) is needed there and keeps weight 1, even where it hurts on other
functions. Only options that are never clearly needed *and* typically under-represented get a
lower weight: their median enrichment over all cells relative to the module's best option.
Script and report: ``dev/studies/priors/study.py``.

The study sampled the configuration space of modde 1.0.0. Options added since (for example
``adaptation_method_F="SUCCESS_RATE"``, ``population_reduction="NONLINEAR"``, the ``LINEAR`` and
``SUCCESS_RATE`` p-best schedules, restarts) were not studied and have weight 1.
"""
from __future__ import annotations

from typing import Any, Mapping

#: Where the current weights come from (shown in the documentation).
SOURCE = ("prior study v1 (D-F7): modde 1.0.0 space, 10 000 uniform configurations per dimension, "
          "BBOB f1-f24, d = 2, 5, 10, 20, 10 instances, budget 10 000·d, elite = top 10 % by ECDF-AUC; "
          "weight 1 for options needed on some function (enrichment >= 1.25), else median enrichment "
          "relative to the module's best option (floor 0.1); mutation_base TARGET set to 1 by hand")

OPTION_PRIORS: Mapping[tuple[str, Any], float] = {
    ('population_reduction', 'NONE'): 0.949,
    ('base_sampler', 'UNIFORM'): 0.912,
    ('base_sampler', 'SOBOL'): 0.942,
    ('base_sampler', 'HALTON'): 0.927,
    ('base_sampler', 'LHS'): 0.977,
    ('oppositional_initialization', 'NONE'): 0.965,
    ('oppositional_initialization', 'OPPOSITE'): 0.978,
    ('mutation_reference', 'RAND'): 0.827,
    ('mutation_reference', 'BEST'): 0.978,
    ('pbest_sampling', 'FIXED'): 0.961,
    ('mutation_use_weighted_F', True): 0.965,
    ('use_archive', False): 0.811,
    ('archive_content', 'TRIALS'): 0.989,
    ('bound_correction', 'COTN'): 0.957,
    ('bound_correction', 'TOROIDAL'): 0.923,
    ('bound_correction', 'MIRROR'): 0.948,
    ('bound_correction', 'HVB'): 0.958,
    ('bound_correction', 'EXPC_TARGET'): 0.949,
    ('bound_correction', 'EXPS'): 0.938,
    ('adaptation_method_F', 'NONE'): 0.546,
    ('adaptation_method_F', 'JDE'): 0.798,
    ('adaptation_method_CR', 'NONE'): 0.939,
    ('adaptation_method_CR', 'SHADE'): 0.996,
    ('adaptation_method_CR', 'LSHADE'): 0.972,
    ('oppositional_generation', False): 0.978,
}
