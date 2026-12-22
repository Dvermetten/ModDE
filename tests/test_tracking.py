"""Customisable statistics (FR-1: ``track``, ``history``) and ioh logging (FR-7: ``log_to``)."""
import glob
import json
import warnings

import ioh
import numpy as np
import pytest

import modde
from modde._tracking import ALWAYS, STATISTICS


def sphere(x):
    return float(np.sum(np.asarray(x) ** 2))


def run(**kw):
    kw.setdefault("budget", 2000)
    kw.setdefault("seed", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return modde.ModularDE(ioh.get_problem(3, 1, 5), **kw).run()


# ---------------------------------------------------------------------------- history (FR-1)


def test_history_always_has_generation_evaluations_best_f():
    opt = run()
    h = opt.history
    assert list(h) == list(ALWAYS) == opt.tracked
    n = len(h["generation"])
    assert n == opt.generation and all(len(v) == n for v in h.values())
    assert h["evaluations"][-1] == opt.evaluations
    assert h["best_f"][-1] == opt.best_f
    assert np.all(np.diff(h["best_f"]) <= 0) and np.all(np.diff(h["evaluations"]) > 0)


def test_every_catalogue_statistic_can_be_tracked():
    opt = run(preset="L-SHADE", track=[n for n in STATISTICS if not STATISTICS[n].per_evaluation])
    h = opt.history
    assert set(STATISTICS) - {n for n in STATISTICS if STATISTICS[n].per_evaluation} == set(h)
    assert h["lambda_"][0] > h["lambda_"][-1]  # linear population size reduction
    assert np.all((h["diversity"] >= 0) & (h["diversity"] < 1))
    assert np.all((h["F_mean"] > 0) & (h["F_mean"] <= 1)) and np.all((h["CR_mean"] >= 0) & (h["CR_mean"] <= 1))
    assert np.all(np.isfinite(h["F_memory_mean"])) and np.all(np.isfinite(h["CR_memory_mean"]))
    assert h["archive_size"].max() > 0
    assert h["lambda_"][-1] == opt.lambda_ and h["archive_size"][-1] == len(opt.archive)


def test_memory_means_are_nan_without_shade():
    h = run(track=["F_memory_mean", "CR_memory_mean"]).history
    assert np.all(np.isnan(h["F_memory_mean"])) and np.all(np.isnan(h["CR_memory_mean"]))


def test_custom_statistics():
    def spread(opt):
        return float(opt.population.std(axis=0).mean())

    opt = run(track=[spread, ("best_x0", lambda o: o.best_x[0]), ("pop", lambda o: o.population.copy())])
    h = opt.history
    assert h["spread"].dtype == float and np.all(h["spread"] > 0)
    assert h["best_x0"][-1] == opt.best_x[0]
    assert h["pop"].shape == (opt.generation, opt.lambda_, 5)  # arrays stack


def test_track_errors():
    with pytest.raises(ValueError, match="unknown statistic 'nope'"):
        run(track=["nope"])
    with pytest.raises(ValueError, match="no usable name"):
        run(track=[lambda o: 1.0])
    with pytest.raises(ValueError, match="tracked twice"):
        run(track=["lambda_", ("lambda_", lambda o: 1)])
    with pytest.raises(TypeError):
        run(track=[3])
    assert run(track=["best_f", "evaluations"]).tracked == list(ALWAYS)  # recorded anyway


def test_per_evaluation_statistics_warn_without_tracking_mode():
    with pytest.warns(UserWarning, match="track_evaluations=True"):
        modde.ModularDE(ioh.get_problem(1, 1, 3), budget=100, track=["curr_F"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        opt = modde.ModularDE(ioh.get_problem(1, 1, 3), budget=300, track=["curr_F"], track_evaluations=True)
    opt.run()
    assert np.all(np.isfinite(opt.history["curr_F"]))


def test_single_track_entry_and_statistic_info():
    assert run(track="diversity").tracked == [*ALWAYS, "diversity"]
    info = modde.statistic_info()
    assert set(info) == set(STATISTICS) and all(info.values())
    assert "bounds" in modde.statistic_info("diversity")
    with pytest.raises(ValueError):
        modde.statistic_info("nope")


def test_asktell_history_matches_modularde():
    opt = run(preset="L-SHADE", track=["lambda_", "F_mean", "diversity"])
    at = modde.AskTellDE(5, -5, 5, budget=2000, seed=1, preset="L-SHADE", track=["lambda_", "F_mean", "diversity"])
    problem = ioh.get_problem(3, 1, 5)
    while not at.stop:
        X = at.ask()
        at.tell(problem(X))
    a, b = at.history, opt.history
    assert set(a) == set(b)
    for name in a:
        if name == "best_f":  # the ask-tell optimizer works on the raw values
            continue
        np.testing.assert_allclose(a[name], b[name], err_msg=name)


def test_record_by_hand_with_single_steps():
    opt = modde.ModularDE(sphere, dim=3, lb=-5, ub=5, budget=500, track=["F_mean"])
    opt.initialize()
    for step in ("sample_parameters", "mutate", "crossover", "correct_bounds", "evaluate", "select", "adapt",
                 "update_stats"):
        getattr(opt, step)()
    opt.record()
    assert len(opt.history["F_mean"]) == 1 and np.isfinite(opt.history["F_mean"][0])


def test_no_row_for_steps_after_the_end():
    opt = run(budget=300)
    n = len(opt.history["generation"])
    assert not opt.step() and len(opt.history["generation"]) == n


# ---------------------------------------------------------------------------- ioh logging (FR-7)


def _read(folder):
    info = json.load(open(glob.glob(str(folder / "*.json"))[0]))
    dat = glob.glob(str(folder / "data_*" / "*.dat"))[0]
    lines = open(dat).read().splitlines()
    header = lines[0].split()
    # every run starts with its own header line (IOHprofiler format)
    rows = np.array([[float(v) for v in line.split()] for line in lines if not line.startswith("evaluations")])
    return info, header, rows


def test_log_to_folder(tmp_path):
    folder = tmp_path / "jSO-run"
    def spread(o):
        return o.population.std() if o.population.size else 0.0

    opt = run(preset="jSO", seed=7, track=["diversity", "F_mean", spread], log_to=folder)
    info, header, rows = _read(folder)
    assert header == ["evaluations", "raw_y", "generation", "diversity", "F_mean", "spread"]
    assert info["algorithm"]["name"] == "jSO-run" and info["algorithm"]["info"].startswith("modde ")
    attrs = {k: v for a in info["experiment_attributes"] for k, v in a.items()}
    assert attrs["preset"] == "jSO" and attrs["modde_version"] == modde.__version__
    resolved = modde.settings_to_dict(opt.core.settings)
    assert attrs["adaptation_method_F"] == str(resolved["adaptation_method_F"])
    assert attrs["lambda0"] == str(resolved["lambda0"]) and attrs["lb"] == "-5.0"
    assert "seed" not in attrs and info["scenarios"][0]["runs"][0]["seed"] == 7
    assert info["scenarios"][0]["runs"][0]["evals"] == opt.evaluations
    assert rows[-1, header.index("generation")] <= opt.generation
    assert opt.logger is not None and opt.problem.state.evaluations == opt.evaluations


def test_log_to_own_logger_is_left_open(tmp_path):
    logger = ioh.logger.Analyzer(root=str(tmp_path), folder_name="mine", algorithm_name="mine")
    for seed in (1, 2):
        problem = ioh.get_problem(1, 1, 3)
        opt = modde.ModularDE(problem, budget=300, seed=seed, track=["F_mean"], log_to=logger)
        opt.run()
        assert opt.logger is logger
        problem.reset()  # ends the run in the logger
    logger.close()
    info, header, _ = _read(tmp_path / "mine")
    assert header == ["evaluations", "raw_y", "generation", "F_mean"]
    assert len(info["scenarios"][0]["runs"]) == 2


def test_log_to_needs_an_ioh_problem(tmp_path):
    with pytest.raises(ValueError, match="needs an ioh problem"):
        modde.ModularDE(sphere, dim=3, lb=-5, ub=5, wrap=False, log_to=tmp_path / "x")
    with pytest.raises(TypeError, match="folder path or an ioh logger"):
        modde.ModularDE(ioh.get_problem(1, 1, 3), log_to=3)
    opt = modde.ModularDE(sphere, dim=3, lb=-5, ub=5, budget=200, log_to=tmp_path / "wrapped").run()
    assert glob.glob(str(tmp_path / "wrapped" / "*.json")) and opt.evaluations == 200


def test_fmin_passes_track_and_log_to(tmp_path):
    res = modde.fmin(sphere, 300, dim=3, lb=-5, ub=5, track=["diversity"], log_to=tmp_path / "f")
    assert "diversity" in res.optimizer.history and glob.glob(str(tmp_path / "f" / "*.json"))
