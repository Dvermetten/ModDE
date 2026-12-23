"""ConfigSpace interface for algorithm configuration and named presets."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ConfigSpace import Configuration, ConfigurationSpace
from ConfigSpace.util import deactivate_inactive_hyperparameters

from . import _core
from . import _registry as R
from ._settings import settings_from_dict, settings_to_dict, warn_user


def get_configspace(
    dim: int,
    add_popsize: bool = True,
    add_initial_FCR: bool = True,
    add_module_params: bool = True,
    priors: bool | Mapping[tuple[str, Any], float] = False,
    simplified: bool = False,
) -> ConfigurationSpace:
    """The configuration space of modde for a ``dim``-dimensional problem.

    Always contains every module (categorical). With ``simplified=True`` it contains only
    the main ones: the mutation (base vector, '-to-X' term, number of differences, archive),
    the crossover, the bound correction, the control of F and CR, population size reduction
    and restarts, with the population size, ``F0``, ``CR0``, the archive rate and the memory
    size. Every other setting keeps its default; the default configuration is the same.

    Numeric groups can be left out:

    - ``add_popsize``: ``lambda0`` (integer, log scale; range depends on ``dim``)
    - ``add_initial_FCR``: ``F0``, ``CR0``
    - ``add_module_params``: parameters of individual modules (archive rate,
      memory size, p-best rates, jDE/SHADE constants, ...), each conditional on
      its module being active.

    The default configuration is classic DE/rand/1/bin. Every configuration in
    the space is valid (no forbidden clauses are needed), up to d = 1111 (Sobol
    sampling has direction numbers for 1111 dimensions).

    For tools that show the space to users, every hyperparameter has a short description
    and its module in ``hp.meta`` (``{"module": ..., "info": ...}``), and the space lists
    its modules with title and description in ``cs.meta["modde_modules"]``
    (see :func:`setting_info` and :func:`module_info`).

    ``priors`` sets how often the options of each module are sampled:

    - ``False`` (default): uniformly;
    - ``True``: with modde's weights (``modde._priors.OPTION_PRIORS``), from a study of how
      often each option appears among the best configurations on BBOB: options that are never
      clearly needed and typically worse are sampled less often (for example
      ``adaptation_method_F="NONE"``), everything else keeps weight 1. Where the
      weights come from is recorded in the space (``cs.meta["modde_priors"]``), so a tuning
      run can say which weights it used;
    - a mapping ``{(setting, option): weight}``: your own relative weights; options that are
      not listed have weight 1, e.g. ``{("restarts", True): 1/9}`` samples restarts 10 % of
      the time.

    Priors change only how configurations are *sampled* (random search, the initial design
    of SMAC, prior-guided acquisition); the space and its default stay the same, and every
    option keeps a positive weight. irace's parameter file cannot express them
    (:mod:`modde.irace` ignores them).
    """
    groups = ["modules"]
    if add_popsize:
        groups.append("population")
    if add_initial_FCR:
        groups.append("initial_FCR")
    if add_module_params:
        groups.append("module_params")
    meta = None
    if priors is True:
        from ._priors import OPTION_PRIORS, SOURCE
        weights: Mapping | None = OPTION_PRIORS
        meta = {"modde_priors": SOURCE}
    elif priors is False or priors is None:
        weights = None
    else:
        weights = dict(priors)
        meta = {"modde_priors": "user mapping"}
    return R._build_configspace(int(dim), tuple(groups), weights, meta,
                                R.SIMPLIFIED if simplified else None)


def setting_info(name: str | None = None) -> str | dict[str, str]:
    """A short description (two or three lines, plain text) of the setting ``name``, for
    tools that show settings to users; without a name, all of them as ``{setting: text}``.
    For example, ``setting_info("use_archive")`` gives "Keep an archive of solutions that
    left the population and let difference vectors draw from it, for more diverse steps
    (JADE)."
    """
    if name is None:
        return {p.name: p.info for p in R.PARAMS}
    name = R.DEPRECATED_NAMES.get(name, (name, None))[0]
    if name not in R.BY_NAME:
        raise ValueError(f"unknown setting {name!r}")
    return R.BY_NAME[name].info


def module_info(name: str | None = None) -> str | dict[str, str]:
    """A short description of the module ``name`` (``"mutation"``, ``"crossover"``, ...:
    the ``module`` in a hyperparameter's ``meta``); without a name, all of them as
    ``{module: text}``, in the order of the documentation. Titles:
    ``cs.meta["modde_modules"]``."""
    if name is None:
        return {c: R.MODULE_INFO[c] for c in R.CATEGORY_TITLES}
    if name not in R.MODULE_INFO:
        raise ValueError(f"unknown module {name!r}; modules: {', '.join(R.CATEGORY_TITLES)}")
    return R.MODULE_INFO[name]


def preset_names() -> list[str]:
    """Names of the available presets (deprecated presets are left out, but still accepted)."""
    return [name for name, p in R.PRESETS.items() if not p.deprecated]


def preset_settings(name: str, dim: int) -> dict[str, Any]:
    """The settings (registry names, only non-defaults) of a preset for ``dim``.
    Names are matched case-insensitively."""
    by_lower = {key.lower(): key for key in R.PRESETS}
    if str(name).lower() not in by_lower:
        raise ValueError(f"unknown preset {name!r}; available: {preset_names()}")
    preset = R.PRESETS[by_lower[str(name).lower()]]
    if preset.deprecated:
        warn_user(f"preset {preset.name!r} is deprecated and will be removed in modde 2.0; "
                  f"{preset.deprecated}", FutureWarning)
    return dict(preset.settings(int(dim)))


def get_presets(dim: int, cs: ConfigurationSpace | None = None) -> dict[str, Configuration]:
    """All presets as configurations of ``get_configspace(dim)`` (deprecated presets are left out).

    A preset configuration can be edited and passed to ``settings_from_config``,
    ``ModularDE(config=...)`` or ``fmin(config=...)``, or used to warm-start a tuner.
    With a restricted space (e.g. ``simplified=True``), presets that use settings the space
    does not contain are left out with a warning: they would be different algorithms.
    """
    cs = cs or get_configspace(dim)
    tunable = {p.name for p in R.PARAMS if p.group is not None and (p.is_module or p.tune is not None)}
    out, skipped = {}, []
    for name in preset_names():
        missing = sorted(k for k in R.PRESETS[name].settings(int(dim)) if k in tunable and k not in cs)
        if missing:
            skipped.append(f"{name} ({', '.join(missing)})")
        else:
            out[name] = R._preset_configuration(name, int(dim), cs)
    if skipped:
        import warnings

        warnings.warn("presets left out, because the configuration space lacks some of their settings: "
                      + "; ".join(skipped), UserWarning, stacklevel=2)
    return out


def settings_from_config(dim: int, config: Configuration | dict, **overrides: Any) -> _core.Settings:
    """Settings from a ConfigSpace configuration; ``overrides`` (e.g. ``lb``, ``ub``,
    ``budget``, ``seed``) are added on top. Every configured value counts as set by
    the user (provenance USER)."""
    values = dict(config)
    values.update(overrides)
    return settings_from_dict(dim, **values)


def config_from_settings(settings: _core.Settings, cs: ConfigurationSpace | None = None) -> Configuration:
    """The configuration of ``cs`` (default: ``get_configspace(settings.dim)``) that
    corresponds to ``settings``. Unset numeric values take their defaults.

    Settings that the space cannot represent (e.g. an ``ensemble``, ``lambda_min`` or a value
    outside the tuning range of a numeric setting that is not in the space) are left out with
    a warning; the problem and run settings (bounds, budget, seed, target, ...) are not part of
    a configuration and are left out silently."""
    cs = cs or get_configspace(settings.dim)
    given = settings_to_dict(settings)
    values = {hp.name: hp.default_value for hp in cs.values()}
    for name in values:
        if name in given:
            values[name] = given[name]
    try:
        config = deactivate_inactive_hyperparameters(values, cs)
    except Exception as exc:  # out-of-range values etc.
        raise ValueError(f"settings do not fit the configuration space: {exc}") from exc
    if settings.resolved:  # report what the configuration does not reproduce
        run = {name: given[name] for name in ("lb", "ub", "budget") if name in given}
        again = settings_to_dict(settings_from_dict(settings.dim, **dict(config), **run).resolve())
        explicit = settings_to_dict(settings, user_only=True, active_only=True)
        lost = sorted(name for name, value in explicit.items()
                      if R.BY_NAME[name].category != "settings" and not _same(value, again.get(name)))
        if lost:
            warn_user(f"config_from_settings: not in the configuration space, left out: {', '.join(lost)}")
    return config


def _same(a: Any, b: Any) -> bool:
    try:
        return bool(np.all(np.asarray(a) == np.asarray(b)))
    except Exception:
        return a == b
