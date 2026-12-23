"""Helpers shared by ``ModularDE`` and ``AskTellDE``: input checks, building the
settings from preset / config / keywords, warnings, and the tracked attributes."""
from __future__ import annotations

import math
import numbers
import warnings
from typing import Any

import numpy as np

from . import _core
from . import _registry as R
from ._settings import _short, arm_overrides, settings_from_dict, settings_to_dict, translate_names
from ._tracking import STATISTICS

#: Attributes of the optimizer state that an ioh logger can watch (the statistics of the
#: catalogue except ``evaluations`` and ``best_f``, which ioh records itself).
TRACKED = tuple(name for name in STATISTICS if name not in ("evaluations", "best_f"))

#: Where a value of a run came from (``describe()``).
SOURCE_TEXT = ("user: set by you; preset: from the preset; default; derived: computed from other settings; "
               "problem: from the ioh problem")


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


#: The population counts as diverged when a coordinate is this many box widths from the centre.
DIVERGENCE_FACTOR = 1e10


def warn_run_state(core: _core.ModularDE, state: dict) -> None:
    """Warn once per optimizer when the objective returned NaN (treated as +inf), and once when
    the population has diverged far beyond the bounds."""
    stats = core.stats  # one wrapper object per call
    n = int(stats.nan_evaluations)
    if n and not state.get("nan_warned"):
        state["nan_warned"] = True
        warnings.warn(f"the objective returned NaN ({n} time{'s' if n > 1 else ''} so far); NaN is "
                      "treated as +inf (worse than any number)", RuntimeWarning, stacklevel=4)
    offset = float(stats.max_offset)
    if offset > DIVERGENCE_FACTOR and not state.get("divergence_warned"):
        state["divergence_warned"] = True
        where = "not finite" if math.isinf(offset) else f"{offset:.1e} box widths from the centre of the bounds"
        hint = (" With bound_correction='NONE' nothing pulls points back; on a region where the objective "
                "is flat (or improves without limit) the differences between individuals can grow every "
                "generation until the coordinates overflow to inf or NaN. A bound correction keeps the "
                "population in the box." if core.settings.modules.bound_correction.name == "NONE" else "")
        warnings.warn(f"the population has diverged: a coordinate is {where} (generation "
                      f"{int(stats.generation)}).{hint}", RuntimeWarning, stacklevel=4)


def setting_sources(settings: _core.Settings, preset_only: set[str], user_names: set[str]) -> dict[str, str]:
    """Where each value came from: user, preset, default, derived or problem."""
    provenance = dict(settings.provenance) if settings.resolved else {}
    problem = set(settings.problem_fields)
    out = {}
    for p in R.PARAMS:
        if p.name in problem:
            out[p.name] = "problem"
        elif p.name in preset_only:
            out[p.name] = "preset"
        elif p.name in user_names:
            out[p.name] = "user"
        elif p.name in provenance:
            out[p.name] = provenance[p.name].name.lower()
        else:
            out[p.name] = "default"
    return out


class SettingsMixin:
    """``settings_dict()``, ``describe()`` and attribute listing, shared by ModularDE and AskTellDE."""

    core: _core.ModularDE
    _sign = 1.0

    def settings_dict(self, user_only: bool = False, active_only: bool = False) -> dict[str, Any]:
        """The settings of this run as keyword arguments (in the problem's sign).

        ``user_only=True`` gives what was set explicitly plus the seed; passing it back
        (e.g. ``ModularDE(problem, **opt.settings_dict(user_only=True))``) repeats the run.
        ``active_only=True`` leaves out settings without effect with the chosen modules.
        Unlike ``settings_to_dict(opt.settings)``, ``target`` and ``initial_fitness``
        are converted back to the problem's sign for maximisation problems.
        """
        values = settings_to_dict(self.core.settings, user_only=user_only, active_only=active_only)
        if self._sign < 0:
            for name in ("target", "initial_fitness"):
                if values.get(name) is not None:
                    values[name] = (-np.asarray(values[name], dtype=float) if name == "initial_fitness"
                                    else -float(values[name]))
        return values

    def describe(self) -> str:
        """A readable overview of the run: the settings that have an effect, grouped by module,
        each with where it came from (set by you, the preset, a default, or derived from other
        settings), and what each ensemble arm changes. Use ``print(opt.describe())``."""
        settings = self.core.settings
        values = self.settings_dict(active_only=True)
        sources = self._state.get("sources", {})
        preset = self._state.get("preset")
        lines = [f"{type(self).__name__}, d = {settings.dim}" + (f", preset {preset}" if preset else "")]
        for category, title in R.CATEGORY_TITLES.items():
            rows = [(n, v) for n, v in values.items() if R.BY_NAME[n].category == category and n != "ensemble"]
            if not rows:
                continue
            lines.append(title)
            texts = [f"{n} = {_short(v, quote=False)}" for n, v in rows]
            width = max(len(t) for t in texts)
            lines += [f"  {t:<{width}}  ({sources.get(n, 'default')})" for t, (n, _) in zip(texts, rows)]
        if settings.ensemble:
            lines.append("Ensemble arms (what each arm changes)")
            for k, arm in enumerate(settings.ensemble):
                own = arm_overrides(arm, settings)
                lines.append(f"  arm {k}: " + (", ".join(f"{n} = {_short(v, quote=False)}" for n, v in own.items())
                                               or "the run's operators"))
        lines.append(f"({SOURCE_TEXT})")
        return "\n".join(lines)

    def _core_names(self) -> set[str]:
        return {n for n in dir(type(self.core)) if not n.startswith("_")}

    def __dir__(self) -> list[str]:
        return sorted(set(object.__dir__(self)) | self._core_names())


class TrackedMixin:
    """The tracked attributes, read from the core statistics.

    They describe the **last evaluated point** (``curr_F``, ``curr_CR``, ``corrected``,
    ``CS``, ``ED``; per point only with ``track_evaluations=True``, NaN otherwise) or the
    **population after the last generation** (``popmean``, ``popstd``, ``F_memory_mean``).
    """

    core: _core.ModularDE

    def _run_constants(self) -> dict:
        """Settings that stay fixed during a run, read once (``core.settings`` copies all settings,
        including the arms and the provenance, on every access)."""
        const = self._state.get("run_constants")
        if const is None:
            s = self.core.settings
            const = self._state["run_constants"] = {
                "width": np.asarray(s.ub, dtype=float) - np.asarray(s.lb, dtype=float),
                "shade_CR": s.adaptation_method_CR.name in ("SHADE", "LSHADE")}
        return const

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

    @property
    def restarts(self) -> int:
        """Number of restarts so far (``restarts=True``)."""
        return self.core.stats.restarts

    @property
    def success_rate(self) -> float:
        """Share of trials selected in the last generation (0.5 before the first and after a restart)."""
        return self.core.stats.success_rate

    @property
    def archive_prob(self) -> float:
        """Probability of taking the archive member from the archive (``archive_selection="ADAPTIVE"``;
        0.5 otherwise)."""
        return self.core.archive_prob

    @property
    def archive_size(self) -> int:
        """Number of solutions in the archive."""
        archive = self.core.archive
        return 0 if archive is None else len(archive)

    @property
    def diversity(self) -> float:
        """Mean over the coordinates of the population's standard deviation, relative to the width
        of the bounds (NaN before the first population)."""
        X = np.asarray(self.core.population)
        if X.size == 0:
            return math.nan
        return float(np.mean(X.std(axis=0) / self._run_constants()["width"]))

    @property
    def F_mean(self) -> float:
        """Mean F used in the last generation (NaN before the first)."""
        F = np.asarray(self.core.F_used)
        return float(F.mean()) if F.size else math.nan

    @property
    def CR_mean(self) -> float:
        """Mean CR used in the last generation (NaN before the first)."""
        CR = np.asarray(self.core.CR_used)
        return float(CR.mean()) if CR.size else math.nan

    @property
    def CR_memory_mean(self) -> float:
        """Mean of the SHADE CR memory with terminal slots as 0 (NaN without SHADE CR adaptation)."""
        if not self._run_constants()["shade_CR"]:
            return math.nan
        M = np.asarray(self.core.memory_CR)
        return float(np.mean(np.where(np.isnan(M) | (M < 0), 0.0, M)))  # NaN or -1: terminal

    # ------------------------------------------------------------------ history (FR-1)

    @property
    def history(self) -> dict[str, np.ndarray]:
        """The tracked statistics, one value per generation: ``generation``, ``evaluations``,
        ``best_f`` and those chosen with ``track=[...]`` (see :func:`modde.statistic_info`)."""
        return self._tracker.history()

    @property
    def tracked(self) -> list[str]:
        """Names of the statistics recorded in :attr:`history`."""
        return self._tracker.names

    def record(self) -> None:
        """Add the current values of the tracked statistics to :attr:`history`. ``step()`` and
        ``tell()`` do this after every generation; call it yourself when running the single
        steps (``mutate()``, ``crossover()``, ...)."""
        self._tracker.record(self)


def writable_core_properties() -> frozenset[str]:
    """Writable state properties of the core optimizer (population, fitness, F, ...)."""
    return frozenset(name for name in dir(_core.ModularDE)
                     if isinstance(getattr(_core.ModularDE, name, None), property)
                     and getattr(_core.ModularDE, name).fset is not None)
