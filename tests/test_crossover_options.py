"""Crossover options and crossover-rate sorting (Phase 6, M6.4).

Operator-level tests against dev/spec/crossover.md §2-3 and adaptation.md §5.
"""
import numpy as np
import pytest

import modde
from conftest import make_de, sphere


def initialized(**kw):
    de = make_de(**kw)
    de.initialize(sphere)
    return de


def crossover_once(de, CR=None):
    de.sample_parameters()
    if CR is not None:
        de.CR_used = np.full(de.lambda_, CR)
    de.mutate()
    de.crossover()


def set_progress(de, t):
    de.stats.evaluations = int(t * de.settings.budget)
    assert de.progress == pytest.approx(t, abs=1e-3)


# ---------------------------------------------------------------- BIN_EXP


@pytest.mark.parametrize("prob, expected", [(0.0, False), (1.0, True)])
def test_bin_exp_with_probability_0_or_1(prob, expected):
    de = initialized(lambda0=10, dim=6, crossover="BIN_EXP", crossover_exp_prob=prob)
    for _ in range(20):
        crossover_once(de)
        assert de.crossover_was_exp is expected


def test_bin_exp_draws_the_type_once_per_generation():
    de = initialized(lambda0=10, dim=8, crossover="BIN_EXP", crossover_exp_prob=0.3)
    n_exp, generations = 0, 2000
    for _ in range(generations):
        crossover_once(de, CR=0.0)
        # CR = 0: binomial and exponential both take exactly one coordinate, so use the type flag
        n_exp += de.crossover_was_exp
    assert n_exp / generations == pytest.approx(0.3, abs=0.035)


def test_bin_exp_generation_is_uniform_over_the_population():
    # CR = 1 everywhere: an exponential generation takes all coordinates (with wrapping), a
    # binomial generation with RAMP in the first half only one. No generation mixes the two.
    de = initialized(lambda0=10, dim=8, crossover="BIN_EXP", crossover_bin_CR="RAMP")
    seen = set()
    for _ in range(50):
        crossover_once(de, CR=1.0)
        expected = 1.0 if de.crossover_was_exp else 1 / 8
        np.testing.assert_allclose(de.CR_actual, expected)
        seen.add(de.crossover_was_exp)
    assert seen == {True, False}


def test_ramp_is_zero_in_the_first_half():
    de = initialized(lambda0=10, dim=8, crossover="BIN_EXP", crossover_exp_prob=0.0, crossover_bin_CR="RAMP")
    set_progress(de, 0.4)
    crossover_once(de, CR=1.0)
    np.testing.assert_allclose(de.CR_actual, 1 / 8)  # only the forced coordinate
    np.testing.assert_allclose(de.CR_used, 1.0)  # the individual's CR is kept (and learned)


def test_ramp_rises_linearly_in_the_second_half():
    d, n = 50, 40
    de = initialized(lambda0=n, dim=d, crossover="BIN_EXP", crossover_exp_prob=0.0, crossover_bin_CR="RAMP")
    set_progress(de, 0.8)  # CR = 2·0.8 − 1 = 0.6
    taken = []
    for _ in range(20):
        crossover_once(de, CR=0.0)
        taken.append(de.CR_actual)
    # expected fraction: 1/d (forced) + (d − 1)/d · 0.6
    assert np.mean(taken) == pytest.approx(1 / d + (d - 1) / d * 0.6, abs=0.01)


def test_adapted_bin_CR_uses_the_individual_CR():
    de = initialized(lambda0=10, dim=8, crossover="BIN_EXP", crossover_exp_prob=0.0)
    set_progress(de, 0.1)
    crossover_once(de, CR=1.0)
    np.testing.assert_allclose(de.CR_actual, 1.0)


# ---------------------------------------------------------------- exponential without wrapping


def taken_mask(de):
    return ~np.isclose(de.trials, de.population)


@pytest.mark.parametrize("crossover", ["EXP", "BIN_EXP"])
def test_exp_without_wrapping_stops_at_the_last_coordinate(crossover):
    d = 6
    extra = {"crossover_exp_prob": 1.0} if crossover == "BIN_EXP" else {}
    de = initialized(lambda0=30, dim=d, crossover=crossover, crossover_exp_wrap=False, **extra)
    starts = set()
    for _ in range(20):
        crossover_once(de, CR=1.0)
        mask = taken_mask(de)
        for i in range(de.lambda_):
            k = int(np.argmax(mask[i]))  # first coordinate from the donor
            expected = np.zeros(d, bool)
            expected[k:] = True  # CR = 1: from the start to the last coordinate, no wrap
            np.testing.assert_array_equal(mask[i], expected)
            assert de.CR_actual[i] == pytest.approx((d - k) / d)
            starts.add(k)
    assert starts == set(range(d))


def test_exp_with_wrapping_takes_all_coordinates_at_CR_1():
    de = initialized(lambda0=10, dim=6, crossover="EXP")
    crossover_once(de, CR=1.0)
    np.testing.assert_allclose(de.CR_actual, 1.0)


def test_exp_block_without_wrapping_is_contiguous():
    d = 10
    de = initialized(lambda0=30, dim=d, crossover="EXP", crossover_exp_wrap=False)
    for _ in range(20):
        crossover_once(de, CR=0.7)
        for row in taken_mask(de):
            idx = np.flatnonzero(row)
            assert len(idx) >= 1
            np.testing.assert_array_equal(idx, np.arange(idx[0], idx[0] + len(idx)))


# ---------------------------------------------------------------- eigen crossover


def test_eigen_prob_frequency():
    de = initialized(lambda0=12, dim=4, eigenvalue_crossover=True, eigen_crossover_prob=0.4)
    n, generations = 0, 2000
    for _ in range(generations):
        crossover_once(de)
        n += de.crossover_was_eigen
    assert n / generations == pytest.approx(0.4, abs=0.035)


def test_eigen_prob_zero_is_coordinate_crossover():
    de = initialized(lambda0=12, dim=4, eigenvalue_crossover=True, eigen_crossover_prob=0.0)
    crossover_once(de, CR=0.0)
    assert not de.crossover_was_eigen
    assert np.all(taken_mask(de).sum(axis=1) == 1)  # one coordinate, axis-aligned


def subset_basis(X, f, subset, size):
    n = len(X)
    k = min(n, max(2, int(np.floor(size * n + 0.5))))
    if subset == "ALL":
        sel = np.arange(n)
    elif subset == "BEST":
        sel = np.argsort(f, kind="stable")[:k]
    else:
        best = X[np.argmin(f)]
        sel = np.argsort(np.sum((X - best) ** 2, axis=1), kind="stable")[:k]
    return np.linalg.eigh(np.cov(X[sel].T))[1]


@pytest.mark.parametrize("subset, size", [("ALL", 0.5), ("BEST", 0.5), ("NEAREST_BEST", 0.5), ("BEST", 0.3)])
def test_eigen_basis_comes_from_the_subset(subset, size):
    # CR = 0: the trial takes one rotated coordinate, so u − x is parallel to one eigenvector of
    # the subset covariance
    d = 4
    de = initialized(lambda0=20, dim=d, eigenvalue_crossover=True, eigen_crossover_subset=subset,
                     eigen_crossover_subset_size=size)
    X, f = de.population, de.fitness
    B = subset_basis(X, f, subset, size)
    B_all = subset_basis(X, f, "ALL", 1.0)
    crossover_once(de, CR=0.0)
    step = de.trials - X
    cos = np.abs(step @ B) / np.linalg.norm(step, axis=1, keepdims=True)
    np.testing.assert_allclose(cos.max(axis=1), 1.0, atol=1e-8)
    if subset != "ALL":  # and not to one of the full population's (generic data)
        cos_all = np.abs(step @ B_all) / np.linalg.norm(step, axis=1, keepdims=True)
        assert np.all(cos_all.max(axis=1) < 1 - 1e-6)


# ---------------------------------------------------------------- CR sorting


def ranks(de):
    r = np.empty(de.lambda_, dtype=int)
    r[np.argsort(de.fitness, kind="stable")] = np.arange(de.lambda_)
    return r


@pytest.mark.parametrize("method", ["SHADE", "LSHADE"])
def test_CR_sorting_assigns_smaller_CR_to_better_individuals(method):
    kw = dict(lambda0=15, dim=5, adaptation_method_CR=method, CR0=0.5, shade_scale_CR=0.3)
    plain = initialized(**kw)
    plain.sample_parameters()
    de = initialized(CR_sorting=True, **kw)
    de.sample_parameters()
    np.testing.assert_array_equal(np.sort(de.CR_used), np.sort(plain.CR_used))  # same draws
    order = np.argsort(de.fitness, kind="stable")
    assert np.all(np.diff(de.CR_used[order]) >= 0)
    np.testing.assert_array_equal(de.CR_used[order], np.sort(plain.CR_used))


def test_CR_sorting_is_applied_after_the_caps():
    de = initialized(lambda0=15, dim=5, adaptation_method_CR="LSHADE", CR_sorting=True, use_jso_caps=True,
                     CR0=0.5, shade_scale_CR=0.3)
    de.sample_parameters()
    order = np.argsort(de.fitness, kind="stable")
    assert np.all(de.CR_used >= 0.7)
    assert np.all(np.diff(de.CR_used[order]) >= 0)


def test_memory_learns_the_sorted_CR():
    de = initialized(lambda0=8, dim=5, adaptation_method_CR="SHADE", CR_sorting=True, memory_size=2)
    de.sample_parameters()
    de.mutate()
    de.crossover()
    de.correct_bounds()
    best = int(np.argmin(de.fitness))
    f = de.fitness + 1.0
    f[best] = de.fitness[best] - 1.0  # only the best individual succeeds
    de.trial_fitness = f
    de.select()
    de.adapt()
    assert de.memory_CR[0] == pytest.approx(de.CR_used[best])
    assert de.CR_used[best] == pytest.approx(de.CR_used.min())


# ---------------------------------------------------------------- warnings and integration


@pytest.mark.parametrize("kw, text", [
    ({"crossover_exp_prob": 0.3}, "crossover_exp_prob"),
    ({"crossover_bin_CR": "RAMP"}, "crossover_bin_CR"),
    ({"crossover_exp_wrap": False}, "crossover_exp_wrap"),
    ({"eigen_crossover_prob": 0.4}, "eigen_crossover_prob"),
    ({"eigen_crossover_subset": "BEST"}, "eigen_crossover_subset"),
    ({"eigenvalue_crossover": True, "eigen_crossover_subset_size": 0.3}, "eigen_crossover_subset_size"),
    ({"CR_sorting": True}, "CR_sorting"),
    ({"adaptation_method_CR": "JDE", "CR_sorting": True}, "CR_sorting"),
])
def test_inactive_options_warn(kw, text):
    with pytest.warns(UserWarning, match=text):
        modde.ModularDE(sphere, dim=3, lb=-5, ub=5, budget=100, **kw)


@pytest.mark.parametrize("kw", [
    {"crossover": "BIN_EXP", "crossover_bin_CR": "RAMP", "crossover_exp_wrap": False,
     "adaptation_method_CR": "SHADE", "CR_sorting": True},
    {"eigenvalue_crossover": True, "eigen_crossover_prob": 0.4, "eigen_crossover_subset": "NEAREST_BEST"},
])
def test_asktell_parity(kw):
    def batch(X):
        return np.sum(np.asarray(X) ** 2, axis=1)

    common = dict(dim=3, lb=-5.0, ub=5.0, budget=600, seed=4, **kw)
    ref = modde.ModularDE(batch, wrap=False, vectorized=True, **common).run()
    at = modde.AskTellDE(**common)
    while not at.stop:
        at.tell(batch(at.ask()))
    np.testing.assert_array_equal(at.population, ref.population)


@pytest.mark.parametrize("kw", [
    {"crossover": "BIN_EXP", "crossover_bin_CR": "RAMP", "crossover_exp_wrap": False,
     "adaptation_method_F": "SHADE", "adaptation_method_CR": "SHADE", "CR_sorting": True,
     "mutation_base": "TARGET", "mutation_reference": "PBEST", "use_archive": True},
    {"eigenvalue_crossover": True, "eigen_crossover_prob": 0.4, "eigen_crossover_subset": "BEST",
     "adaptation_method_F": "SHADE", "adaptation_method_CR": "SHADE"},
])
def test_combinations_solve_the_sphere(kw):
    opt = modde.ModularDE(sphere, dim=5, lb=-5, ub=5, budget=20000, seed=3, **kw).run()
    assert opt.best_f < 1e-6
