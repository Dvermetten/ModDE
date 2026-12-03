"""Rank-based donor selection and success-rate control (Phase 6, M6.3).

Operator-level tests against dev/spec/mutation.md §3-4 and adaptation.md §1, §2.
"""
import warnings

import numpy as np
import pytest

import modde
from conftest import make_de, sphere
from modde._settings import make_settings

N = 10


def initialized(**kw):
    de = make_de(**kw)
    de.initialize(sphere)
    return de


def ranks(de):
    """Rank of every population member (0 = best), ties by index as in argsort."""
    r = np.empty(de.lambda_, dtype=int)
    r[np.argsort(de.fitness, kind="stable")] = np.arange(de.lambda_)
    return r


def expected_counts(weights_by_rank, rank_of, excluded_of):
    """Expected number of draws of each member: for target i, P(j) = w_j / sum of the allowed w."""
    w = np.asarray(weights_by_rank)[rank_of]
    counts = np.zeros(len(w))
    for i in range(len(w)):
        allowed = np.ones(len(w), bool)
        allowed[list(excluded_of(i))] = False
        counts[allowed] += w[allowed] / w[allowed].sum()
    return counts


def draw_many(de, generations):
    """Mutate repeatedly on a frozen population; returns the last_parents of every target."""
    out = []
    for _ in range(generations):
        de.sample_parameters()
        de.mutate()
        out.append([list(p) for p in de.last_parents])
    return out


def assert_frequencies(observed, expected, rtol=0.05):
    observed = np.asarray(observed, float) / np.sum(observed)
    expected = np.asarray(expected, float) / np.sum(expected)
    np.testing.assert_allclose(observed, expected, rtol=rtol, atol=0.004)


# ---------------------------------------------------------------- rank-based selection


@pytest.mark.parametrize("selection, pressure", [("LINEAR_RANK", None), ("EXP_RANK", 3.0), ("EXP_RANK", 1.0)])
def test_r1_is_drawn_with_rank_weights(selection, pressure):
    extra = {} if pressure is None else {"donor_selection_pressure": pressure}
    de = initialized(lambda0=N, dim=2, mutation_base="TARGET", donor_selection=selection,
                     donor_selection_roles="R1", **extra)
    k = np.arange(N)
    w = N - k if selection == "LINEAR_RANK" else np.exp(-pressure * k / N)
    counts = np.zeros(N)
    for parents in draw_many(de, 3000):
        for p in parents:
            counts[p[0]] += 1
    assert_frequencies(counts, expected_counts(w, ranks(de), lambda i: [i]))


def test_r2_role_ranks_only_the_second_member():
    de = initialized(lambda0=N, dim=2, mutation_base="TARGET", donor_selection="LINEAR_RANK",
                     donor_selection_roles="R2")
    c1, c2 = np.zeros(N), np.zeros(N)
    for parents in draw_many(de, 3000):
        for p in parents:
            c1[p[0]] += 1
            c2[p[1]] += 1
    assert_frequencies(c1, expected_counts(np.ones(N), ranks(de), lambda i: [i]))
    assert np.corrcoef(c2, -ranks(de))[0, 1] > 0.95  # better members are drawn more often


def test_ranked_members_are_distinct_and_avoid_target_and_reference():
    de = initialized(lambda0=6, dim=2, mutation_base="TARGET", mutation_reference="BEST",
                     mutation_n_comps=2, donor_selection="EXP_RANK")
    best = int(np.argmin(de.fitness))
    for parents in draw_many(de, 200):
        for i, p in enumerate(parents):
            assert len(p) == 4 and len(set(p)) == 4 and i not in p
            assert best not in p  # room: 6 - {i} - {best} = 4 members


def test_reference_is_only_avoided_if_there_is_room():
    de = initialized(lambda0=3, dim=2, mutation_base="TARGET", mutation_reference="BEST",
                     donor_selection="LINEAR_RANK")
    best = int(np.argmin(de.fitness))
    seen_best = False
    for parents in draw_many(de, 100):
        for i, p in enumerate(parents):
            assert len(set(p)) == 2 and i not in p
            seen_best |= best in p
    assert seen_best  # 3 - {i} - {best} = 1 < 2 members needed: best is allowed


def test_ranked_r2_comes_from_the_archive_with_probability_a_over_a_plus_lambda():
    de = make_de(lambda0=N, dim=2, mutation_base="TARGET", donor_selection="LINEAR_RANK", use_archive=True,
                 archive_rate=2.0)
    de.initialize(sphere)
    while len(de.archive) < 12:
        de.step(sphere)
    a = len(de.archive)
    from_archive = [len(p) == 1 for parents in draw_many(de, 2000) for p in parents]
    assert np.mean(from_archive) == pytest.approx(a / (a + N), abs=0.015)


def test_uniform_r2_with_archive_in_ranked_mode_uses_p_union_a():
    de = make_de(lambda0=N, dim=2, mutation_base="TARGET", donor_selection="EXP_RANK",
                 donor_selection_roles="R1", use_archive=True, archive_rate=2.0)
    de.initialize(sphere)
    while len(de.archive) < 12:
        de.step(sphere)
    a = len(de.archive)
    from_archive = [len(p) == 1 for parents in draw_many(de, 2000) for p in parents]
    # uniform over P u A, population draws equal to i or r1 rejected: P(archive) = a / (a + N - 2)
    assert np.mean(from_archive) == pytest.approx(a / (a + N - 2), abs=0.015)


def test_donor_selection_without_difference_vectors_warns():
    s = make_settings(3, lb=-5, ub=5, mutation_base="TARGET", mutation_reference="BEST", mutation_n_comps=0,
                      donor_selection="EXP_RANK").resolve()
    assert any("donor_selection" in w for w in s.warnings)
    with pytest.warns(UserWarning, match="donor_selection_pressure has no effect: it is used only when donor_selection = EXP_RANK"):
        modde.ModularDE(lambda x: 0.0, dim=3, lb=-5, ub=5, donor_selection="LINEAR_RANK", donor_selection_pressure=2.0)


# ---------------------------------------------------------------- success rate


def one_selection(de, n_better, n_ties=0):
    de.sample_parameters()
    de.mutate()
    de.crossover()
    de.correct_bounds()
    f = de.fitness + 1.0
    f[:n_better] = de.fitness[:n_better] - 1.0
    f[n_better:n_better + n_ties] = de.fitness[n_better:n_better + n_ties]
    de.trial_fitness = f
    de.select()
    de.adapt()


def test_success_rate_counts_selected_trials_including_ties():
    de = initialized(lambda0=N, dim=2)
    assert de.stats.success_rate == 0.5  # before the first generation (L-SRTDE)
    one_selection(de, 3, n_ties=2)
    assert de.stats.success_rate == pytest.approx(5 / N)
    one_selection(de, 0)
    assert de.stats.success_rate == 0.0


def test_success_rate_F_before_the_first_generation():
    de = initialized(lambda0=2000, dim=2, adaptation_method_F="SUCCESS_RATE")
    de.sample_parameters()
    F = de.F_used
    assert np.all((F >= 0) & (F <= 1))
    assert np.mean(F) == pytest.approx(0.4 + 0.25 * np.tanh(5 * 0.5), abs=0.002)  # SR = 0.5
    assert np.std(F) == pytest.approx(0.02, rel=0.1)


@pytest.mark.parametrize("n_better", (0, 4, 10))
def test_success_rate_F_follows_the_last_generation(n_better):
    de = initialized(lambda0=10, dim=2, adaptation_method_F="SUCCESS_RATE")
    one_selection(de, n_better)
    F = np.concatenate([(de.sample_parameters(), de.F_used)[1] for _ in range(100)])
    assert np.all((F >= 0) & (F <= 1))
    assert np.mean(F) == pytest.approx(0.4 + 0.25 * np.tanh(5 * n_better / 10), abs=0.002)


@pytest.mark.parametrize("n_better", (0, 2, 5))
def test_success_rate_pbest_pool(n_better):
    n = 100
    de = initialized(lambda0=n, dim=2, mutation_base="TARGET", mutation_reference="PBEST", mutation_n_comps=0,
                     pbest_sampling="SUCCESS_RATE")
    one_selection(de, n_better)
    sr = de.stats.success_rate
    k = max(2, int(n * 0.7 * np.exp(-7 * sr)))
    rank_of = ranks(de)
    seen = set()
    for _ in range(50):
        de.sample_parameters()
        de.F_used = np.ones(n)
        de.mutate()
        X, V = de.population, de.donors
        for i in range(n):  # donor = x_i + 1·(x_ref − x_i) = x_ref
            ref = int(np.argmin(np.sum((X - V[i]) ** 2, axis=1)))
            seen.add(rank_of[ref])
    assert max(seen) == k - 1 and len(seen) == k


def test_success_rate_is_reset_by_a_restart():
    de = initialized(lambda0=10, dim=2, restarts=True)
    one_selection(de, 0)
    assert de.stats.success_rate == 0.0
    de.initialize(sphere)
    assert de.stats.success_rate == 0.5


def test_pbest_sr_rate_inactive_warning():
    with pytest.warns(UserWarning, match="pbest_sr_rate has no effect"):
        modde.ModularDE(lambda x: 0.0, dim=3, lb=-5, ub=5, mutation_reference="PBEST", pbest_sr_rate=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        modde.ModularDE(lambda x: 0.0, dim=3, lb=-5, ub=5, mutation_reference="PBEST", pbest_sampling="SUCCESS_RATE",
                        pbest_sr_rate=0.5, pbest_sr_decay=3.0)


# ---------------------------------------------------------------- actual CR, extra fixed slot


@pytest.mark.parametrize("crossover", ("BIN", "EXP"))
@pytest.mark.parametrize("CR, expected", [(0.0, 0.2), (1.0, 1.0)])
def test_actual_CR(crossover, CR, expected):
    de = initialized(lambda0=8, dim=5, crossover=crossover)
    de.sample_parameters()
    de.CR_used = np.full(8, CR)
    de.mutate()
    de.crossover()
    np.testing.assert_allclose(de.CR_actual, expected)  # CR = 0: only the forced coordinate, 1/5


def test_memory_learns_the_actual_CR():
    de = initialized(lambda0=8, dim=5, adaptation_method_CR="LSHADE", memory_CR_record="ACTUAL",
                     memory_size=2, CR0=0.9)
    de.sample_parameters()
    de.CR_used = np.zeros(8)  # sampled 0: LSHADE would mark the slot terminal
    de.mutate()
    de.crossover()
    de.correct_bounds()
    f = de.fitness.copy()
    f[:3] -= 1.0
    f[3:] += 1.0
    de.trial_fitness = f
    de.select()
    de.adapt()
    assert de.memory_CR[0] == pytest.approx(0.2)  # Lehmer mean of 1/5, not terminal


def test_extra_fixed_slot():
    de = initialized(lambda0=6000, dim=2, memory_size=2, memory_fixed_slot="EXTRA", F0=0.2, CR0=0.2,
                     shade_scale_F=1e-6, shade_scale_CR=1e-6, adaptation_method_F="SHADE",
                     adaptation_method_CR="SHADE")
    assert len(de.memory_F) == 2
    de.sample_parameters()
    at_fixed = de.CR_used > 0.5
    assert at_fixed.mean() == pytest.approx(1 / 3, abs=0.03)  # slot 3 of 2 + 1
    np.testing.assert_allclose(de.CR_used[at_fixed], 0.9, atol=1e-3)


def test_extra_fixed_slot_updates_only_the_real_slots():
    de = initialized(lambda0=10, dim=2, memory_size=2, memory_fixed_slot="EXTRA", adaptation_method_F="SHADE",
                     adaptation_method_CR="SHADE")
    for expected in (1, 0, 1):
        one_selection(de, 2)
        assert de.memory_index == expected


# ---------------------------------------------------------------- presets and integration


@pytest.mark.parametrize("name", ("LSHADE-RSP", "L-SRTDE-like"))
def test_new_presets_solve_the_sphere(name):
    from modde._registry import PRESETS
    opt = modde.ModularDE(lambda x: float(np.sum(np.asarray(x) ** 2)), dim=5, lb=-5, ub=5, budget=20000, seed=3, **PRESETS[name].settings(5)).run()
    assert opt.best_f < 1e-8


@pytest.mark.parametrize("name", ("LSHADE-RSP", "L-SRTDE-like"))
def test_asktell_parity_of_new_presets(name):
    from modde._registry import PRESETS

    def batch(X):
        return np.sum(np.asarray(X) ** 2, axis=1)

    common = dict(dim=3, lb=-5.0, ub=5.0, budget=900, seed=4, **PRESETS[name].settings(3))
    ref = modde.ModularDE(batch, wrap=False, vectorized=True, **common).run()
    at = modde.AskTellDE(**common)
    while not at.stop:
        X = at.ask()
        at.tell(batch(X))
    np.testing.assert_array_equal(at.population, ref.population)
