"""Edge cases from the review of PR #11: non-finite credits, termination with a pending restart,
and the tolerance of the snapshot merge tool."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import modde

ARMS = [{"mutation_base": "TARGET", "mutation_reference": "PBEST", "use_archive": True},
        {"mutation_base": "RAND"}]


def scripted(*phases):
    """Objective by evaluation count: phases (until, value); the last value holds afterwards."""
    count = {"n": 0}

    def value(n):
        return next((v for until, v in phases if n < until), phases[-1][1])

    def f(X):
        X = np.atleast_2d(X)
        out = np.array([value(count["n"] + j) for j in range(len(X))], dtype=float)
        count["n"] += len(X)
        return out

    return f


def increasing():
    """Every evaluation is worse than all earlier ones: no trial is ever selected."""
    count = {"n": 0}

    def f(X):
        X = np.atleast_2d(X)
        out = count["n"] + np.arange(len(X), dtype=float)
        count["n"] += len(X)
        return out

    return f


# ---------------------------------------------------------------- ensemble credits


def test_success_rate_credit_without_selections_and_floor_zero():
    opt = modde.ModularDE(increasing(), dim=3, lb=-5, ub=5, budget=600, seed=1, lambda0=20, ensemble=ARMS,
                          ensemble_credit="SUCCESS_RATE", ensemble_window=1, ensemble_floor=0.0,
                          wrap=False, vectorized=True)
    for _ in range(5):
        opt.step()
    np.testing.assert_allclose(opt.core.arm_shares, 0.5)


def test_improvement_credit_with_infinite_relative_gain():
    # parents at f = 1e-300, trials at -1e300: finite gain, infinite gain relative to |f_parent|
    opt = modde.ModularDE(scripted((20, 1e-300), (np.inf, -1e300)), dim=3, lb=-5, ub=5, budget=600, seed=1, lambda0=20,
                          ensemble=ARMS, ensemble_credit="IMPROVEMENT", ensemble_window=1,
                          wrap=False, vectorized=True)
    for _ in range(3):
        opt.step()
        shares = np.asarray(opt.core.arm_shares)
        assert np.all(np.isfinite(shares)) and shares.sum() == pytest.approx(1.0)


# ---------------------------------------------------------------- adaptive archive probability


def test_adaptive_archive_probability_with_overflowing_gains():
    # initial population at 2; generation 1 improves every individual to 1 (fills the archive);
    # generation 2: trials at -1e308, so each gain (1 + 1e308) / 1 is finite, but their sum overflows
    opt = modde.ModularDE(scripted((20, 2.0), (40, 1.0), (np.inf, -1e308)), dim=3, lb=-5, ub=5, budget=600,
                          seed=1, lambda0=20, mutation_base="TARGET", mutation_reference="PBEST", use_archive=True,
                          archive_selection="ADAPTIVE", wrap=False, vectorized=True)
    opt.step()
    opt.step()
    assert len(opt.core.archive_used) == 20 and sum(u == 1 for u in opt.core.archive_used) >= 2
    assert np.isfinite(opt.core.archive_prob) and 0.1 <= opt.core.archive_prob <= 0.9


# ---------------------------------------------------------------- stop request with a pending restart


def restart_pending(asktell):
    """An optimizer whose (constant) objective has triggered a restart."""
    if asktell:
        opt = modde.AskTellDE(dim=2, lb=-5, ub=5, budget=5000, seed=1, lambda0=10, restarts=True)
        while not opt.core.restart_pending:
            X = opt.ask()
            opt.tell(np.ones(len(X)))
    else:
        opt = modde.ModularDE(lambda x: 1.0, dim=2, lb=-5, ub=5, budget=5000, seed=1, lambda0=10, restarts=True)
        while not opt.core.restart_pending:
            opt.step()
    return opt


def test_core_step_honours_a_stop_request_before_restarting():
    opt = restart_pending(asktell=False)
    opt.core.stop_requested = True
    before = opt.core.stats.evaluations
    assert opt.core.step(lambda x: 1.0) is False
    assert opt.core.stats.evaluations == before and opt.core.stats.restarts == 0


def test_ask_raises_after_a_stop_request_with_a_pending_restart():
    opt = restart_pending(asktell=True)
    opt.core.stop_requested = True
    assert opt.stop
    with pytest.raises(StopIteration):
        opt.ask()


# ---------------------------------------------------------------- snapshot merge tool


def merge_tool():
    path = Path(__file__).resolve().parents[1] / "tools" / "merge_snapshot.py"
    spec = importlib.util.spec_from_file_location("merge_snapshot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("old, new, ok", [
    ([0.0, 5.0], [1e-8, 5.0], True),        # absolute tolerance near 0, as in test_regression.py
    ([1000.0], [1000.0 + 5e-4], True),       # relative tolerance
    ([0.0], [1e-5], False),                  # beyond the tolerance
    ([1.0], [float("nan")], False),
])
def test_merge_tool_uses_the_regression_tolerance(tmp_path, old, new, ok):
    stored, fresh = tmp_path / "stored.json", tmp_path / "snapshot.json"
    stored.write_text(json.dumps({"case": old}), encoding="utf-8")
    fresh.write_text(json.dumps({"case": new, "added": [1.0]}), encoding="utf-8")
    assert merge_tool().main([str(fresh), "--into", str(stored)]) == (0 if ok else 1)
    merged = json.loads(stored.read_text(encoding="utf-8"))
    assert ("added" in merged) == ok and merged["case"] == old
