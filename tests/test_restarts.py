"""Non-linear population size reduction and restarts (Phase 6, M6.2).

Tests against dev/spec/population_size.md.
"""
import numpy as np
import pytest

import modde
from conftest import make_de, sphere
from modde._settings import make_settings


def flat(x):
    return 1.0


def flat_batch(X):
    return np.ones(len(X))


def sphere_batch(X):
    return np.sum(np.asarray(X) ** 2, axis=1)


def run(f, **kw):
    kw = {"dim": 3, "lb": -5.0, "ub": 5.0, "seed": 2, "wrap": False, "vectorized": True, **kw}
    return modde.ModularDE(f, **kw).run()


# ---------------------------------------------------------------- non-linear reduction


@pytest.mark.parametrize("schedule", ("LINEAR", "NONLINEAR"))
def test_population_size_schedule(schedule):
    de = make_de(lambda0=50, lambda_min=4, budget=2000, population_reduction=schedule)
    de.initialize(sphere)
    for _ in range(10):
        de.sample_parameters()
        de.mutate()
        de.crossover()
        de.correct_bounds()
        de.evaluate(sphere)
        de.select()
        de.adapt()
        t = de.progress
        shape = t if schedule == "LINEAR" else t ** (1 - t)
        assert de.lambda_ == round(50 + (4 - 50) * shape)


def test_nonlinear_shrinks_faster_early():
    lin = run(sphere_batch, lambda0=60, budget=3000, population_reduction="LINEAR", max_generations=5)
    nonlin = run(sphere_batch, lambda0=60, budget=3000, population_reduction="NONLINEAR", max_generations=5)
    assert nonlin.core.lambda_ < lin.core.lambda_


# ---------------------------------------------------------------- restart triggers


def test_equal_fitness_triggers_restart():
    opt = run(flat_batch, lambda0=20, budget=200, restarts=True, restart_stagnation=1.0)
    # every generation the whole population is equal: restart after each generation
    assert opt.core.stats.restarts >= 3
    assert opt.evaluations == 200


def test_equal_fraction_one_switches_the_trigger_off():
    opt = run(flat_batch, lambda0=20, budget=200, restarts=True, restart_equal_fraction=1.0,
              restart_stagnation=1.0)
    assert opt.core.stats.restarts == 0


def test_stagnation_triggers_restart():
    # flat function, equality trigger off: only stagnation (no improvement for 10 % of the budget)
    opt = run(flat_batch, lambda0=10, budget=1000, restarts=True, restart_equal_fraction=1.0,
              restart_stagnation=0.1)
    # after each (re)initialisation: > 100 evaluations without improvement, i.e. 11 generations
    # (110 evaluations) plus the 10 new initial evaluations: about 1000 / 120 restarts
    assert 6 <= opt.core.stats.restarts <= 9


def test_no_restart_without_enough_budget_for_a_new_population():
    opt = run(flat_batch, lambda0=20, budget=55, restarts=True)
    # after the first generation 15 evaluations remain (< 20 initial candidates)
    assert opt.core.stats.restarts == 0
    assert opt.evaluations == 55


# ---------------------------------------------------------------- restart response


def test_restart_resets_population_schedule_and_memories():
    de = make_de(dim=3, lambda0=20, lambda_min=4, budget=2000, population_reduction="LINEAR", restarts=True,
                 adaptation_method_F="SHADE", adaptation_method_CR="SHADE", F0=0.5, CR0=0.5,
                 use_archive=True, mutation_base="TARGET", mutation_reference="PBEST", restart_stagnation=1.0)
    de.initialize(flat)
    de.memory_F = np.full(len(de.memory_F), 0.9)
    de.step(flat)  # one generation on a flat function: all equal -> restart pending
    assert de.restart_pending and de.stats.restarts == 0
    E0 = de.stats.evaluations
    assert de.progress == 0.0  # every schedule starts again on the remaining budget
    de.initialize(flat)  # the restart: a new initialisation (step() does this first)
    assert de.stats.restarts == 1 and not de.restart_pending
    assert de.stats.evaluations == E0 + 20
    assert de.progress == pytest.approx(20 / (2000 - E0))  # the schedule runs on the remaining budget
    assert de.lambda_ == 20
    np.testing.assert_array_equal(de.memory_F, 0.5)  # memories reset to F0
    assert de.archive.shape[0] == 0


def test_restart_keeps_the_best_point():
    def f(X):
        X = np.asarray(X)
        return np.where(np.abs(X[:, 0]) < 0.5, 0.0, 1.0)  # a plateau with a better region

    opt = run(f, lambda0=20, budget=400, restarts=True, restart_keep_best=True, restart_stagnation=1.0)
    core = opt.core
    assert core.stats.restarts >= 1
    if core.stats.best_f == 0.0:
        assert np.any(np.all(core.population == core.stats.best_x, axis=1))


def test_restart_samples_instead_of_reusing_initial_population():
    init = np.zeros((20, 3))
    opt = run(flat_batch, lambda0=20, budget=200, restarts=True, initial_population=init)
    assert opt.core.stats.restarts >= 1
    assert np.ptp(opt.population) > 0  # new random points, not the given (identical) ones


def test_restart_resolution_warnings():
    with pytest.warns(UserWarning, match="restart_tol has no effect: it is used only when restarts = True"):
        modde.ModularDE(lambda x: 0.0, dim=3, lb=-5, ub=5, restart_tol=1e-8)


# ---------------------------------------------------------------- integration


@pytest.mark.parametrize("one_by_one", (False, True))
def test_asktell_parity_with_restarts(one_by_one):
    common = dict(dim=3, lb=-5.0, ub=5.0, budget=600, seed=4, lambda0=15, restarts=True,
                  population_reduction="LINEAR", restart_stagnation=0.05)
    ref = modde.ModularDE(flat_batch, wrap=False, vectorized=True, **common).run()
    assert ref.core.stats.restarts >= 1
    at = modde.AskTellDE(**common)
    while not at.stop:
        if one_by_one:
            i, x = at.ask_one()
            at.tell_one(i, 1.0)
        else:
            X = at.ask()
            at.tell(flat_batch(X))
    np.testing.assert_array_equal(at.population, ref.population)
    assert at.evaluations == ref.evaluations == 600
    assert at.core.stats.restarts == ref.core.stats.restarts


def test_restarts_help_on_a_deceptive_landscape():
    """Two basins (minima 0 and 0.5); DE with a tiny population converges into either.
    With restarts, (almost) every run ends in the global basin (f < 0.25)."""
    def f(X):
        X = np.asarray(X)
        return np.minimum(np.sum((X - 3) ** 2, axis=1), 0.5 + np.sum((X + 3) ** 2, axis=1))

    hits = {False: 0, True: 0}
    for seed in range(10):
        for restarts in hits:
            extra = {"restart_tol": 1e-8} if restarts else {}
            opt = run(f, seed=seed, lambda0=6, budget=6000, restarts=restarts, **extra)
            hits[restarts] += opt.best_f < 0.25
    assert hits[True] >= 9 and hits[True] > hits[False]
