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
) -> ConfigurationSpace:
    """The configuration space of modde for a ``dim``-dimensional problem.

    Always contains every module (categorical). Numeric groups can be left out:

    - ``add_popsize``: ``lambda0`` (integer, log scale; range depends on ``dim``)
    - ``add_initial_FCR``: ``F0``, ``CR0``
    - ``add_module_params``: parameters of individual modules (archive rate,
      memory size, p-best rates, jDE/SHADE constants, ...), each conditional on
      its module being active.

    The default configuration is classic DE/rand/1/bin. Every configuration in
    the space is valid (no forbidden clauses are needed).

    ``priors`` sets how often the options of each module are sampled:

    - ``False`` (default): uniformly;
    - ``True``: with modde's weights (``modde._priors.OPTION_PRIORS``), which are to come from
      a study of how often each option appears among the best configurations on BBOB. That
      table is still empty, so ``priors=True`` currently samples uniformly too. Where the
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
    return R._build_configspace(int(dim), tuple(groups), weights, meta)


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
    """
    cs = cs or get_configspace(dim)
    return {name: R._preset_configuration(name, int(dim), cs) for name in preset_names()}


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
