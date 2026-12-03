"""Helpers shared by ``ModularDE`` and ``AskTellDE``: input checks, building the
settings from preset / config / keywords, warnings, and the tracked attributes."""
from __future__ import annotations

import numbers
import warnings
from typing import Any

import numpy as np

from . import _core
from . import _registry as R
from ._settings import arm_overrides, settings_from_dict, settings_to_dict, translate_names

#: Attributes of the optimizer state that an ioh logger can watch (D-B8).
TRACKED = ("curr_F", "curr_CR", "corrected", "corr_so_far", "CS", "ED", "popmean", "popstd",
           "F_memory_mean", "generation")


def as_int(name: str, value: Any, minimum: int = 0) -> int:
    """An integer argument; whole-number floats (1e4) are accepted, others are an error."""
    value = value.item() if isinstance(value, np.generic) else value
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if int(value) < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value!r}")
    return int(value)


def collect_values(dim: int, preset: str | None, config: Any, kwargs: dict[str, Any]
                   ) -> tuple[dict[str, Any], set[str], set[str]]:
    """Settings from a preset or a configuration, with keyword arguments on top.

    Returns the values, the names that only the preset set, and the names the user set (in a
    configuration or as keywords; deprecated names translated)."""
    from .configspace import preset_settings

    kwargs = translate_names(kwargs)
    config = translate_names(dict(config)) if config is not None else None

    if preset is not None and config is not None:
        raise ValueError("pass either `preset` or `config`, not both (a configuration is complete "
                         "and would replace the preset; get_presets(dim)[name] gives a preset as a "
                         "configuration to edit)")
    values: dict[str, Any] = {}
    preset_only: set[str] = set()
    if preset is not None:
        values.update(preset_settings(preset, dim))
        preset_only = set(values) - set(kwargs)
    if config is not None:
        values.update(dict(config))
    values.update(kwargs)
    return values, preset_only, set(kwargs) | set(config or {})


def check_settings_alone(**given: Any) -> None:
    """With complete core ``settings``, the other ways of configuring must not be used."""
    used = [name for name, value in given.items()
            if value is not None and not (isinstance(value, dict) and not value)]
    if used:
        raise ValueError(f"`settings` is complete; it cannot be combined with {', '.join(used)} "
                         "(set these values in the settings, e.g. with settings_from_dict)")


def user_names_of(values: dict[str, Any]) -> list[set[str]]:
    """The setting names each ensemble arm in ``values`` sets itself (deprecated names translated,
    without warning: the settings were already built)."""
    arms = values.get("ensemble") or []
    return [{R.DEPRECATED_NAMES.get(n, (n,))[0] for n in arm} if hasattr(arm, "keys") else set()
            for arm in arms]


def inactive_message(name: str, settings: dict[str, Any]) -> str:
    """'<name> has no effect: it is used only when ...' (the registry's activity rule)."""
    return f"{name} has no effect: it is used only when {R.inactive_reason(R.BY_NAME[name], settings)}"


def emit_warnings(core: _core.ModularDE, preset_only: set[str], user_names: set[str],
                  arm_names: list[set[str]] | None = None, stacklevel: int = 3) -> list[str]:
    """Warn about settings without effect (after resolution).

    - Every setting the user gave (module option or value) that is inactive under the registry's
      ``active_when`` rules is reported, with the rule ("it is used only when ...").
    - The core reports real conflicts (e.g. ``mutation_n_comps = 0`` without a reference term).
      Its warnings about values that came from the preset (not from the user) are dropped: the
      preset is not wrong just because the user changed a module.
    """
    messages = [m for m in core.settings.warnings
                if not any(m.startswith(f"{name} has no effect") for name in preset_only)]
    settings = core.settings
    full = settings_to_dict(settings)
    # With an ensemble, a run option is active if the run or any arm uses it; an arm reports the
    # settings it sets itself (spec/ensemble.md).
    arms = [settings_to_dict(arm) for arm in settings.ensemble]
    if arm_names is None:  # complete settings were given: the arms' own module options
        arm_names = [{n for n in arm_overrides(arm, settings) if n in R.BY_NAME and R.BY_NAME[n].is_module}
                     for arm in settings.ensemble]
    for name in sorted(user_names):
        p = R.BY_NAME.get(name)
        if p is None:
            continue
        if p.category == "ensemble" and not arms:
            messages.append(f"{name} has no effect without an ensemble")
        elif p.active_when and not R.is_active(p, full) and not any(R.is_active(p, a) for a in arms):
            messages.append(inactive_message(name, full))
    for k, (own, arm_full) in enumerate(zip(arm_names, arms)):
        for name in sorted(own):
            p = R.BY_NAME.get(name)
            if p is not None and p.active_when and not R.is_active(p, arm_full):
                messages.append(f"ensemble arm {k}: {inactive_message(name, arm_full)}")
    for message in messages:
        warnings.warn(message, UserWarning, stacklevel=stacklevel)
    return messages


def warn_nan(core: _core.ModularDE, state: dict) -> None:
    """Warn once per optimizer when the objective returned NaN (treated as +inf)."""
    n = int(core.stats.nan_evaluations)
    if n and not state.get("nan_warned"):
        state["nan_warned"] = True
        warnings.warn(f"the objective returned NaN ({n} time{'s' if n > 1 else ''} so far); NaN is "
                      "treated as +inf (worse than any number)", RuntimeWarning, stacklevel=4)


class TrackedMixin:
    """The tracked attributes, read from the core statistics (D-B8).

    They describe the **last evaluated point** (``curr_F``, ``curr_CR``, ``corrected``,
    ``CS``, ``ED``; per point only with ``track_evaluations=True``, NaN otherwise) or the
    **population after the last generation** (``popmean``, ``popstd``, ``F_memory_mean``).
    """

    core: _core.ModularDE

    @property
    def curr_F(self) -> float:
        """F used for the last evaluated point (NaN unless ``track_evaluations=True``)."""
        return self.core.stats.curr_F

    @property
    def curr_CR(self) -> float:
        """CR used for the last evaluated point (NaN unless ``track_evaluations=True``)."""
        return self.core.stats.curr_CR

    @property
    def corrected(self) -> float:
        """1.0 if bound correction changed the last evaluated point, else 0.0."""
        return float(self.core.stats.corrected)

    @property
    def corr_so_far(self) -> int:
        """Number of evaluated points that bound correction changed so far."""
        return self.core.stats.corr_so_far

    @property
    def CS(self) -> float:
        """Cosine similarity of the steps from the parent to the corrected and to the uncorrected
        trial (normalised space; 0 if the last point was not corrected)."""
        return self.core.stats.CS

    @property
    def ED(self) -> float:
        """Euclidean distance between the corrected and the uncorrected trial (normalised space;
        0 if the last point was not corrected)."""
        return self.core.stats.ED

    @property
    def popmean(self) -> float:
        """Mean over all coordinates of all individuals (one number)."""
        return self.core.stats.popmean

    @property
    def popstd(self) -> float:
        """Standard deviation over all coordinates of all individuals pooled (not a diversity measure)."""
        return self.core.stats.popstd

    @property
    def F_memory_mean(self) -> float:
        """Mean of the SHADE F memory (NaN without SHADE F adaptation)."""
        return self.core.stats.F_memory_mean

    @property
    def generation(self) -> int:
        """Number of completed generations."""
        return self.core.stats.generation


def writable_core_properties() -> frozenset[str]:
    """Writable state properties of the core optimizer (population, fitness, F, ...)."""
    return frozenset(name for name in dir(_core.ModularDE)
                     if isinstance(getattr(_core.ModularDE, name, None), property)
                     and getattr(_core.ModularDE, name).fset is not None)
