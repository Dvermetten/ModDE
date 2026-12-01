"""Generalised success-history memory and p-best options (Phase 6, M6.1).

Operator-level tests against dev/spec/adaptation.md §2, §4 and mutation.md §3.
"""
import numpy as np
import pytest

from conftest import make_de, sphere
from modde import _core
from modde._settings import make_settings

SHADE = {"adaptation_method_F": "SHADE", "adaptation_method_CR": "SHADE"}
LSHADE_CR = {"adaptation_method_F": "SHADE", "adaptation_method_CR": "LSHADE"}


def initialized(**kw):
    de = make_de(**kw)
    de.initialize(sphere)
    return de


def select_with_gains(de, gains, F=None, CR=None, shift=None):
    """One selection in which the first len(gains) trials improve by `gains`."""
    de.sample_parameters()
    de.mutate()
    de.crossover()
    X = de.population
    de.trials = X + (0.0 if shift is None else shift)
    de.correct_bounds()
    if F is not None:
        de.F_used = F
    if CR is not None:
        de.CR_used = CR
    f_trial = de.fitness + 1.0
    f_trial[: len(gains)] = de.fitness[: len(gains)] - np.asarray(gains)
    de.trial_fitness = f_trial
    de.select()
    de.adapt()
    return X


def lehmer(w, s):
    return np.sum(w * s**2) / np.sum(w * s)


# ---------------------------------------------------------------- weights and smoothing


@pytest.mark.parametrize("c", (1.0, 0.5, 0.1))
def test_memory_learning_rate_smooths_the_update(c):
    de = initialized(lambda0=10, memory_size=3, F0=0.4, CR0=0.6, memory_learning_rate=c, **SHADE)
    F, CR = np.linspace(0.2, 0.9, 10), np.linspace(0.1, 0.8, 10)
    gains = np.array([1.0, 2.0, 3.0])
    select_with_gains(de, gains, F, CR)
    w = gains / gains.sum()
    assert de.memory_F[0] == pytest.approx((1 - c) * 0.4 + c * lehmer(w, F[:3]))
    assert de.memory_CR[0] == pytest.approx((1 - c) * 0.6 + c * np.sum(w * CR[:3]))
    assert de.memory_index == 1


def test_memory_weights_equal_gives_unweighted_means():
    de = initialized(lambda0=10, memory_size=1, memory_weights="EQUAL", **SHADE)
    F, CR = np.linspace(0.2, 0.9, 10), np.linspace(0.1, 0.8, 10)
    select_with_gains(de, [1.0, 50.0, 1000.0], F, CR)
    assert de.memory_F[0] == pytest.approx(np.sum(F[:3] ** 2) / np.sum(F[:3]))  # JADE: mean_L
    assert de.memory_CR[0] == pytest.approx(np.mean(CR[:3]))  # JADE: mean_A


def test_memory_weights_distance_uses_trial_parent_distance():
    de = initialized(lambda0=10, memory_size=1, memory_weights="DISTANCE", **SHADE)
    F, CR = np.linspace(0.2, 0.9, 10), np.linspace(0.1, 0.8, 10)
    shift = np.zeros((10, 5))
    shift[0, 0], shift[1, 1], shift[2, :2] = 0.1, 0.3, (0.3, 0.4)  # distances 0.1, 0.3, 0.5
    X = de.population
    shift = np.clip(X + shift, -5, 5) - X  # stay in bounds
    dist = np.linalg.norm(shift[:3], axis=1)
    select_with_gains(de, [100.0, 1.0, 1.0], F, CR, shift=shift)  # gains must not matter
    w = dist / dist.sum()
    assert de.memory_F[0] == pytest.approx(lehmer(w, F[:3]))  # DISH
    assert de.memory_CR[0] == pytest.approx(np.sum(w * CR[:3]))


# ---------------------------------------------------------------- fixed slot


def test_fixed_slot_is_sampled_at_0_9():
    de = initialized(lambda0=4000, dim=2, memory_size=2, memory_fixed_slot="LAST", F0=0.2, CR0=0.2,
                     shade_scale_F=1e-6, shade_scale_CR=1e-6, **SHADE)
    de.sample_parameters()
    F, CR = de.F_used, de.CR_used
    at_fixed = CR > 0.5  # CR ~ N(location, 1e-6): no tails
    assert abs(at_fixed.mean() - 0.5) < 0.05  # slot 1 of 2 is fixed
    np.testing.assert_allclose(CR[at_fixed], 0.9, atol=1e-3)
    np.testing.assert_allclose(CR[~at_fixed], 0.2, atol=1e-3)
    # one slot for F and CR (Cauchy F: compare medians, the tails are heavy)
    assert np.median(F[at_fixed]) == pytest.approx(0.9, abs=1e-3)
    assert np.median(F[~at_fixed]) == pytest.approx(0.2, abs=1e-3)


def test_fixed_slot_index_cycles_over_all_slots():
    """As in the iL-SHADE/jSO code, the fixed slot is written (but never read)."""
    de = initialized(lambda0=10, memory_size=2, memory_fixed_slot="LAST", **SHADE)
    for expected in (1, 0, 1):
        select_with_gains(de, [1.0])
        assert de.memory_index == expected


def test_fixed_slot_with_one_slot_warns():
    s = make_settings(5, lb=-5, ub=5, memory_size=1, memory_fixed_slot="LAST", **SHADE).resolve()
    assert any("memory_fixed_slot" in w for w in s.warnings)


# ---------------------------------------------------------------- terminal CR value


def test_numeric_terminal_value_is_smoothed_and_not_sticky():
    de = initialized(lambda0=10, memory_size=1, CR0=0.8, memory_learning_rate=0.5,
                     memory_terminal_CR="NUMERIC", **LSHADE_CR)
    select_with_gains(de, [1.0], CR=np.zeros(10))
    assert de.memory_CR[0] == pytest.approx((0.8 - 1.0) / 2)  # jSO code: (old + (-1)) / 2
    de.sample_parameters()
    assert np.all(de.CR_used == 0)  # a negative slot gives CR = 0
    CR = np.full(10, 0.6)
    select_with_gains(de, [1.0], CR=CR)
    assert de.memory_CR[0] == pytest.approx((-0.1 + 0.6) / 2)  # not sticky


def test_sticky_terminal_value_stays_terminal_with_smoothing():
    de = initialized(lambda0=10, memory_size=1, memory_learning_rate=0.5, **LSHADE_CR)
    select_with_gains(de, [1.0], CR=np.zeros(10))
    assert np.isnan(de.memory_CR[0])
    select_with_gains(de, [1.0], CR=np.full(10, 0.6))
    assert np.isnan(de.memory_CR[0])  # the L-SHADE paper: stays terminal


# ---------------------------------------------------------------- F redraw


@pytest.mark.parametrize("redraw", ("NEW_SLOT", "SAME_SLOT"))
def test_F_redraw_slot(redraw):
    """Slot 0 has location 0.02 (44 % of its draws are <= 0), slot 1 location 0.9; scale 0.1.

    P(0 < F < 0.5 | slot): 0.884 for slot 0, 0.044 for slot 1. SAME_SLOT keeps the slot
    (each slot ends with probability 1/2): 0.464. NEW_SLOT redraws the slot as well, so the
    accepted slot is 0 with probability 0.563 / (0.563 + 0.965) = 0.368: 0.353."""
    de = initialized(lambda0=40000, dim=2, budget=50000, memory_size=2, shade_F_redraw=redraw, **SHADE)
    de.memory_F = np.array([0.02, 0.9])
    de.sample_parameters()
    small = np.mean(de.F_used < 0.5)
    assert small == pytest.approx(0.464 if redraw == "SAME_SLOT" else 0.353, abs=0.015)


# ---------------------------------------------------------------- caps


def test_ilshade_caps_at_start():
    de = initialized(use_ilshade_caps=True, CR0=0.2, F0=0.95)
    de.sample_parameters()
    assert np.all(de.CR_used == 0.5) and np.all(de.F_used == 0.7)


def test_ilshade_caps_late():
    # budget such that the progress after initialisation is 0.6: CR free, F <= 0.9
    de = initialized(lambda0=30, budget=50, use_ilshade_caps=True, CR0=0.2, F0=0.95)
    assert de.progress == pytest.approx(0.6)
    de.sample_parameters()
    assert np.all(de.CR_used == 0.2) and np.all(de.F_used == 0.9)


def test_both_caps_is_an_error():
    with pytest.raises(ValueError, match="use_jso_caps and use_ilshade_caps"):
        make_settings(5, lb=-5, ub=5, use_jso_caps=True, use_ilshade_caps=True).resolve()


def test_memory_learning_rate_zero_is_an_error():
    with pytest.raises(ValueError, match="memory_learning_rate"):
        make_settings(5, lb=-5, ub=5, memory_learning_rate=0.0, **SHADE).resolve()


# ---------------------------------------------------------------- p-best


def pbest_vectors(de, w=1.0):
    X, F = de.population, de.F_used
    return [X[i] + (de.donors[i] - X[i] - F[i] * (X[p[0]] - X[p[1]])) / (w * F[i])
            for i, p in enumerate(de.last_parents)]


def pbest_ranks(de):
    order = np.argsort(de.fitness, kind="stable")
    X = de.population
    return [int(np.argmin(np.linalg.norm(X[order] - v, axis=1))) for v in pbest_vectors(de)]


@pytest.mark.parametrize("budget, k", [(10**6, 20), (80, 12), (10**9, 20)])
def test_linear_pbest_schedule(budget, k):
    """p = pbest_rate + (end - pbest_rate)·t, pool = max(2, round(p·λ))."""
    de = initialized(lambda0=40, budget=budget, mutation_base="TARGET", mutation_reference="PBEST",
                     pbest_sampling="LINEAR", pbest_rate=0.5, pbest_rate_end=0.1)
    t = de.progress
    expected = max(2, round((0.5 + (0.1 - 0.5) * t) * 40))
    assert expected == k
    for _ in range(5):
        de.sample_parameters()
        de.mutate()
        assert max(pbest_ranks(de)) < k


def test_linear_pbest_pool_is_at_least_two():
    de = initialized(lambda0=40, mutation_base="TARGET", mutation_reference="PBEST",
                     pbest_sampling="LINEAR", pbest_rate=0.01, pbest_rate_end=0.01)
    ranks = []
    for _ in range(10):
        de.sample_parameters()
        de.mutate()
        ranks += pbest_ranks(de)
    assert set(ranks) == {0, 1}


def test_pbest_rate_end_is_derived():
    s = make_settings(5, lb=-5, ub=5, mutation_base="TARGET", mutation_reference="PBEST",
                      pbest_sampling="LINEAR", pbest_rate=0.3).resolve()
    assert s.pbest_rate_end == pytest.approx(0.15)
    assert s.provenance["pbest_rate_end"] == _core.Provenance.DERIVED


@pytest.mark.parametrize("exclude", (True, False))
def test_pbest_exclude_target_in_the_first_half(exclude):
    de = initialized(lambda0=10, mutation_base="TARGET", mutation_reference="PBEST",
                     pbest_sampling="FIXED", pbest_rate=0.2, pbest_exclude_target=exclude)  # pool: top 2
    order = np.argsort(de.fitness, kind="stable")
    own = 0
    for _ in range(40):
        de.sample_parameters()
        de.mutate()
        ranks = pbest_ranks(de)
        own += sum(ranks[i] == r for r, i in enumerate(order[:2]))
    assert (own == 0) if exclude else (own > 10)


def test_pbest_exclude_target_ends_at_half_budget():
    de = initialized(lambda0=10, budget=18, mutation_base="TARGET", mutation_reference="PBEST",
                     pbest_sampling="FIXED", pbest_rate=0.2, pbest_exclude_target=True)
    assert de.progress >= 0.5
    order = np.argsort(de.fitness, kind="stable")
    own = 0
    for _ in range(40):
        de.sample_parameters()
        de.mutate()
        ranks = pbest_ranks(de)
        own += sum(ranks[i] == r for r, i in enumerate(order[:2]))
    assert own > 10


# ---------------------------------------------------------------- presets


@pytest.mark.parametrize("name", ("JADE", "iL-SHADE", "jSO", "DISH"))
def test_new_presets_run(name):
    import modde

    res = modde.fmin(sphere, budget=10000, dim=5, lb=-5, ub=5, preset=name, seed=3)
    assert res.f < 1e-3
