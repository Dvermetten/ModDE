"""Prior weights of module options for the configuration space (D-F7).

``OPTION_PRIORS[(setting, option)]`` is the relative sampling weight of one option of a
categorical (or boolean) module; options that are not listed have weight 1. The weights are
used only when the configuration space is built with priors
(``modde.get_configspace(dim, priors=True)``); the default space samples every option uniformly.

The table is derived from data (D-F7): a study that samples configurations uniformly from the
whole space, runs them on benchmark problems, and measures how much more often each option
appears among the best configurations than it was sampled. Until that study has been run the
table is empty, so ``priors=True`` gives the uniform space.
"""
from __future__ import annotations

from typing import Any, Mapping

#: Where the current weights come from (shown in the documentation).
SOURCE = "none yet: the prior study (D-F7) has not been run; all weights are 1"

OPTION_PRIORS: Mapping[tuple[str, Any], float] = {}
