"""Customisable statistics (FR-1) and the ready-made ioh logger (FR-7).

``track=[...]`` chooses statistics from :data:`STATISTICS` or adds your own callables
``f(opt) -> value``. They are recorded once per generation in ``opt.history``, and with
``log_to=...`` an ioh logger watches them (``ModularDE`` only).
"""
from __future__ import annotations

import math
import operator
import os
import warnings
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np


class Statistic(NamedTuple):
    """A statistic of the catalogue: ``value(opt)`` and a one-line description."""

    value: Callable[[Any], Any]
    info: str
    per_evaluation: bool = False  #: refers to the last evaluated point (needs track_evaluations=True)


def _attr(name: str) -> Callable[[Any], Any]:
    return operator.attrgetter(name)  # C-implemented: recorded once per generation


#: Recorded in ``history`` in every run.
ALWAYS = ("generation", "evaluations", "best_f")

#: The statistics that ``track`` accepts by name.
STATISTICS: dict[str, Statistic] = {
    "generation": Statistic(_attr("generation"), "Completed generations."),
    "evaluations": Statistic(_attr("evaluations"), "Evaluations used."),
    "best_f": Statistic(_attr("best_f"), "Best objective value found (in the problem's sign)."),
    "lambda_": Statistic(_attr("lambda_"), "Current population size."),
    "archive_size": Statistic(_attr("archive_size"), "Number of solutions in the archive."),
    "diversity": Statistic(_attr("diversity"), "Mean over the coordinates of the population's standard "
                                               "deviation, relative to the width of the bounds."),
    "F_mean": Statistic(_attr("F_mean"), "Mean F used in the last generation."),
    "CR_mean": Statistic(_attr("CR_mean"), "Mean CR used in the last generation."),
    "F_memory_mean": Statistic(_attr("F_memory_mean"), "Mean of the SHADE F memory (NaN without SHADE F "
                                                       "adaptation)."),
    "CR_memory_mean": Statistic(_attr("CR_memory_mean"), "Mean of the SHADE CR memory, terminal slots as 0 "
                                                         "(NaN without SHADE CR adaptation)."),
    "success_rate": Statistic(_attr("success_rate"), "Share of trials selected in the last generation."),
    "archive_prob": Statistic(_attr("archive_prob"), "Probability of taking the archive member from the "
                                                     "archive (archive_selection='ADAPTIVE'; 0.5 otherwise)."),
    "restarts": Statistic(_attr("restarts"), "Restarts so far (restarts=True)."),
    "popmean": Statistic(_attr("popmean"), "Mean over all coordinates of all individuals (as in 0.0.4)."),
    "popstd": Statistic(_attr("popstd"), "Standard deviation over all coordinates of all individuals pooled "
                                         "(as in 0.0.4; not a diversity measure, see 'diversity')."),
    "corr_so_far": Statistic(_attr("corr_so_far"), "Evaluated points changed by bound correction so far."),
    "curr_F": Statistic(_attr("curr_F"), "F used for the last evaluated point.", True),
    "curr_CR": Statistic(_attr("curr_CR"), "CR used for the last evaluated point.", True),
    "corrected": Statistic(_attr("corrected"), "1 if bound correction changed the last evaluated point.", True),
    "CS": Statistic(_attr("CS"), "Cosine similarity of the corrected and the uncorrected step of the last "
                                 "evaluated point (0 if not corrected).", True),
    "ED": Statistic(_attr("ED"), "Distance between the corrected and the uncorrected last evaluated point "
                                 "(normalised space; 0 if not corrected).", True),
}


def statistic_info(name: str | None = None) -> str | dict[str, str]:
    """A one-line description of the statistic ``name`` that ``track=[...]`` accepts; without a
    name, all of them as ``{name: text}``."""
    if name is None:
        return {n: s.info for n, s in STATISTICS.items()}
    if name not in STATISTICS:
        raise ValueError(f"unknown statistic {name!r}; known: {', '.join(STATISTICS)}")
    return STATISTICS[name].info


def parse_track(track: Any, track_evaluations: bool) -> list[tuple[str, Callable[[Any], Any]]]:
    """``(name, value function)`` per tracked statistic: the ones always recorded, then ``track``.

    ``track`` holds names from :data:`STATISTICS`, callables ``f(opt)`` (named by their
    ``__name__``) or ``(name, callable)`` pairs."""
    if track is None:
        track = ()
    elif isinstance(track, (str, tuple)) or callable(track):
        track = [track]  # a single entry
    elif not isinstance(track, Sequence):
        raise TypeError("track must be a list of statistic names, callables or (name, callable) pairs")
    out = [(n, STATISTICS[n].value) for n in ALWAYS]
    per_eval = []
    for item in track:
        if isinstance(item, str):
            if item not in STATISTICS:
                raise ValueError(f"unknown statistic {item!r} in track; known: {', '.join(STATISTICS)} "
                                 "(or pass a callable f(opt) or a (name, callable) pair)")
            name, fn = item, STATISTICS[item].value
            if STATISTICS[item].per_evaluation:
                per_eval.append(item)
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) and callable(item[1]):
            name, fn = item
        elif callable(item):
            name = getattr(item, "__name__", "")
            if not name.isidentifier():
                raise ValueError(f"the callable {item!r} in track has no usable name (a lambda?): "
                                 "pass it as a (name, callable) pair")
            fn = item
        else:
            raise TypeError(f"track entries are statistic names, callables or (name, callable) pairs, "
                            f"got {item!r}")
        if any(name == n for n, _ in out):
            if name in ALWAYS and isinstance(item, str):
                continue  # recorded anyway
            raise ValueError(f"statistic {name!r} is tracked twice")
        out.append((name, fn))
    if per_eval and not track_evaluations:
        warnings.warn(f"{', '.join(per_eval)} describe the last evaluated point and are only kept up to "
                      "date with track_evaluations=True (otherwise curr_F and curr_CR are NaN)",
                      UserWarning, stacklevel=4)
    return out


class Tracker:
    """Records the tracked statistics once per generation."""

    def __init__(self, items: list[tuple[str, Callable[[Any], Any]]]) -> None:
        self.items = items
        self.rows: dict[str, list[Any]] = {name: [] for name, _ in items}
        self.last_mark: tuple[int, int] | None = None

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.items]

    def record(self, opt: Any) -> None:
        for name, fn in self.items:
            self.rows[name].append(fn(opt))

    def record_if_new(self, opt: Any) -> None:
        """Record unless nothing happened since the last row (a step after the end of the run)."""
        stats = opt.core.stats
        mark = (int(stats.generation), int(stats.evaluations))
        if mark != self.last_mark and mark[1] > 0:
            self.last_mark = mark
            self.record(opt)

    def history(self) -> dict[str, np.ndarray]:
        out = {}
        for name, values in self.rows.items():
            try:
                out[name] = np.asarray(values, dtype=float)
            except (TypeError, ValueError):  # values of a user callable that are not numbers
                out[name] = np.asarray(values, dtype=object)
        return out


class Watched:
    """The tracked statistics as attributes, for ``ioh.logger.Analyzer.watch``."""

    def __init__(self, opt: Any, items: list[tuple[str, Callable[[Any], Any]]]) -> None:
        object.__setattr__(self, "_opt", opt)
        object.__setattr__(self, "_items", dict(items))

    def __getattr__(self, name: str) -> float:
        items = object.__getattribute__(self, "_items")
        if name not in items:
            raise AttributeError(name)
        try:
            return float(items[name](object.__getattribute__(self, "_opt")))
        except (TypeError, ValueError):
            return math.nan  # not a number: ioh logs a number per column


# ---------------------------------------------------------------------------- ioh logging (FR-7)


def _attribute_text(value: Any) -> str:
    """A setting as the text of an ioh experiment attribute. ioh writes it into its JSON without
    escaping, so quotes and backslashes are removed."""
    if isinstance(value, np.ndarray):
        value = value.item(0) if value.size and np.all(value == value.flat[0]) else value.ravel().tolist()
    if isinstance(value, (list, tuple)):
        value = ";".join(map(str, value))
    text = repr(value) if isinstance(value, float) else str(value)
    return text.replace('"', "").replace("'", "").replace("\\", "/")


def experiment_attributes(opt: Any) -> dict[str, str]:
    """Every resolved setting of ``opt``, the preset and the modde version, as ioh attributes."""
    from . import __version__
    from ._settings import settings_to_dict

    attrs = {"modde_version": __version__, "preset": str(opt._state.get("preset") or "none")}
    for name, value in settings_to_dict(opt.core.settings).items():
        if name != "seed" and value is not None:
            attrs[name] = _attribute_text(value)
    return attrs


def make_logger(opt: Any, log_to: Any, watch: list[tuple[str, Callable[[Any], Any]]]) -> tuple[Any, bool]:
    """The ioh logger for ``log_to`` (a folder path, or an ioh logger), attached to ``opt.problem``.
    Returns the logger and whether modde owns it (and closes it at the end of the run)."""
    import ioh

    names = [n for n, _ in watch if n not in ("evaluations", "best_f")]  # ioh logs these itself
    if isinstance(log_to, (str, os.PathLike)):
        from . import __version__

        path = os.path.abspath(os.fspath(log_to))
        root, folder = os.path.split(path)
        logger = ioh.logger.Analyzer(root=root, folder_name=folder, algorithm_name=folder,
                                     algorithm_info=f"modde {__version__}")
        logger.set_experiment_attributes(experiment_attributes(opt))
        seed = int(opt.core.settings.seed)
        if seed >= 2 ** 53:
            warnings.warn(f"seed {seed} is not exact in the ioh log, whose run attributes are floats; "
                          "use a seed below 2**53 to reproduce the run from the log", UserWarning, stacklevel=3)
        logger.add_run_attribute("seed", float(seed))
        owned = True
    elif hasattr(log_to, "watch") and hasattr(log_to, "close"):
        logger, owned = log_to, False
    else:
        raise TypeError("log_to must be a folder path or an ioh logger")
    logger.watch(Watched(opt, watch), names)
    opt.problem.attach_logger(logger)
    return logger, owned
