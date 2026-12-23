"""Small operators and NL-SHADE-RSP's memory rules (Phase 6, M6.6).

Operator-level tests against dev/spec/mutation.md §5-6, crossover.md §1, selection_archive.md §4
and adaptation.md §2.
"""
import warnings

import numpy as np
import pytest

import modde
from conftest import make_de, sphere
from modde._registry import PRESETS

N = 10


def initialized(**kw):
    de = make_de(**kw)
    de.initialize(sphere)
    return de


def generation(de, f_trial=None):
    """One generation by hand; f_trial(de) gives the trial fitness (default: evaluate the sphere)."""
    de.sample_parameters()
    de.mutate()
    de.crossover()
    de.correct_bounds()
    if f_trial is None:
        de.trial_fitness = np.sum(de.trials_corrected ** 2, axis=1)
    else:
        de.trial_fitness = f_trial(de)
    de.select()
    de.adapt()


# ---------------------------------------------------------------- crossover = NONE


def test_crossover_none_takes_the_donor():
    de = initialized(lambda0=N, crossover="NONE", CR0=0.0)
    de.sample_parameters()
    de.mutate()
    de.crossover()
    np.testing.assert_array_equal(de.trials, de.donors)
    np.testing.assert_array_equal(de.CR_actual, np.ones(N))
    assert not de.crossover_was_exp and not de.crossover_was_eigen


def test_crossover_none_warnings():
    # crossover = NONE does not use CR or the eigenbasis: these options are inactive (registry conditions)
    with pytest.warns(UserWarning, match="eigen_crossover has no effect"):
        modde.ModularDE(sphere, dim=3, lb=-5, ub=5, crossover="NONE", eigen_crossover=True)
    with pytest.warns(UserWarning, match="adaptation_method_CR has no effect"):
        modde.ModularDE(sphere, dim=3, lb=-5, ub=5, crossover="NONE", adaptation_method_CR="SHADE")
    with pytest.warns(UserWarning, match="CR_sorting has no effect"):
        modde.ModularDE(sphere, dim=3, lb=-5, ub=5, crossover="NONE", adaptation_method_CR="SHADE",
                        CR_sorting=True)


def test_crossover_none_in_the_configspace():
    cs = modde.get_configspace(3)
    for config in cs.sample_configuration(300):
        if config["crossover"] == "NONE":
            for name in ("eigen_crossover", "adaptation_method_CR", "CR0", "CR_sorting", "jde_tau_CR"):
                assert name not in config


# ---------------------------------------------------------------- reference scale (current-to-rand)


def reference_ratios(de):
    """(v - x_i) / (x_ref - x_i) per coordinate, with F = 0 so that only the reference term is left."""
    X, V = de.population, de.donors
    out = []
    for i, parents in enumerate(de.last_parents):
        ref = parents[0]  # TARGET base: the RAND reference is the first parent drawn
        out.append((V[i] - X[i]) / (X[ref] - X[i]))
    return np.array(out)


@pytest.mark.parametrize("scale", ["UNIFORM", "UNIFORM_PER_COORDINATE"])
def test_uniform_reference_scale(scale):
    de = initialized(lambda0=200, dim=4, mutation_base="TARGET", mutation_reference="RAND", F0=0.0,
                     mutation_reference_scale=scale)
    de.sample_parameters()
    de.mutate()
    K = reference_ratios(de)
    assert np.all((K >= 0) & (K <= 1))
    assert K.mean() == pytest.approx(0.5, abs=0.05)
    spread = np.ptp(K, axis=1)
    if scale == "UNIFORM":  # one K per individual
        np.testing.assert_allclose(spread, 0.0, atol=1e-9)
    else:  # one K per coordinate
        assert np.all(spread > 1e-6)


def test_F_reference_scale_is_the_default():
    de = initialized(lambda0=20, dim=3, mutation_base="TARGET", mutation_reference="RAND", F0=0.3,
                     mutation_n_comps=0)
    de.sample_parameters()
    de.mutate()
    np.testing.assert_allclose(reference_ratios(de), 0.3)


def test_reference_scale_warnings():
    with pytest.warns(UserWarning, match="mutation_use_weighted_F has no effect"):
        modde.ModularDE(sphere, dim=3, lb=-5, ub=5, mutation_reference="PBEST", mutation_use_weighted_F=True,
                        mutation_reference_scale="UNIFORM")
    with pytest.warns(UserWarning, match="mutation_use_weighted_F has no effect"):
        modde.ModularDE(sphere, dim=3, lb=-5, ub=5, mutation_use_weighted_F=True)
    cs = modde.get_configspace(3)
    for config in cs.sample_configuration(300):
        if config.get("mutation_reference_scale") != "F":
            assert "mutation_use_weighted_F" not in config
    with pytest.warns(UserWarning, match="mutation_reference_scale has no effect"):
        modde.ModularDE(sphere, dim=3, lb=-5, ub=5, mutation_reference_scale="UNIFORM")


# ---------------------------------------------------------------- ordered donors


@pytest.mark.parametrize("selection", ["UNIFORM", "EXP_RANK"])
def test_ordered_donors_sort_reference_and_first_pair(selection):
    de = initialized(lambda0=N, dim=3, mutation_base="TARGET", mutation_reference="RAND", F0=0.5,
                     mutation_ordered_donors=True, donor_selection=selection, mutation_n_comps=2)
    X, f = de.population, de.fitness
    for _ in range(20):
        de.sample_parameters()
        de.mutate()
        for i, parents in enumerate(de.last_parents):
            ref, r1, r2, r3, r4 = parents
            b, m, w = sorted((r1, r2, ref), key=lambda k: f[k])
            expected = X[i] + 0.5 * (X[b] - X[i]) + 0.5 * (X[m] - X[w]) + 0.5 * (X[r3] - X[r4])
            np.testing.assert_allclose(de.donors[i], expected, rtol=1e-12, atol=1e-12)


def test_ordered_donors_with_pbest():
    """The p-best member (top 5) and x_r1, x_r2 are sorted: best -> reference, median - worst."""
    de = initialized(lambda0=N, dim=3, mutation_base="TARGET", mutation_reference="PBEST", F0=0.5,
                     pbest_sampling="FIXED", pbest_rate=0.5, mutation_ordered_donors=True)
    X, f = de.population, de.fitness
    pool = np.argsort(f, kind="stable")[:5]
    de.sample_parameters()
    de.mutate()
    for i, (r1, r2) in enumerate(de.last_parents):  # recorded as drawn, before sorting
        matches = []
        for k in pool:
            b, m, w = sorted((r1, r2, k), key=lambda j: f[j])
            expected = X[i] + 0.5 * (X[b] - X[i]) + 0.5 * (X[m] - X[w])
            matches.append(np.allclose(de.donors[i], expected, rtol=1e-12, atol=1e-12))
        assert any(matches)


def test_ordered_donors_do_not_use_the_archive():
    with pytest.warns(UserWarning, match="mutation_ordered_donors draws its three members from the population"):
        modde.ModularDE(sphere, dim=3, lb=-5, ub=5, mutation_reference="PBEST", mutation_ordered_donors=True,
                        use_archive=True)
    de = initialized(lambda0=N, dim=2, mutation_base="TARGET", mutation_reference="PBEST",
                     mutation_ordered_donors=True, use_archive=True)
    for _ in range(10):
        generation(de)
    assert len(de.archive) > 0
    de.sample_parameters()
    de.mutate()
    assert all(len(p) == 2 for p in de.last_parents)  # r1 and r2 from the population


def test_ordered_donors_without_difference_vector_warns():
    with pytest.warns(UserWarning, match="mutation_ordered_donors has no effect when mutation_n_comps = 0"):
        modde.ModularDE(sphere, dim=3, lb=-5, ub=5, mutation_reference="BEST", mutation_n_comps=0,
                        mutation_ordered_donors=True)


# ---------------------------------------------------------------- adaptive archive probability


def with_archive(selection="UNIFORM", n_archive=12, **kw):
    de = initialized(lambda0=N, dim=2, mutation_base="TARGET", mutation_reference="PBEST", use_archive=True,
                     archive_rate=2.0, archive_selection="ADAPTIVE", donor_selection=selection, **kw)
    while len(de.archive) < n_archive:
        generation(de)
    return de


@pytest.mark.parametrize("selection", ["UNIFORM", "EXP_RANK"])
def test_adaptive_archive_draws_with_probability_pA(selection):
    de = with_archive(selection, donor_selection_roles="R2") if selection != "UNIFORM" else with_archive()
    pA = de.archive_prob
    used = []
    for _ in range(1500):
        de.sample_parameters()
        de.mutate()
        used += list(de.archive_used)
        for i, p in enumerate(de.last_parents):
            assert len(p) == (1 if de.archive_used[i] == 1 else 2)
    assert set(used) <= {0, 1}
    assert np.mean(used) == pytest.approx(pA, abs=0.015)


def test_empty_archive_draws_from_the_population():
    de = initialized(lambda0=N, dim=2, use_archive=True, archive_selection="ADAPTIVE")
    de.sample_parameters()
    de.mutate()
    assert list(de.archive_used) == [0] * N
    assert de.archive_prob == 0.5


def expected_pA(used, f_parent, f_trial):
    """NL-SHADE-RSP code: means over the selected archive trials and the remaining trials."""
    sel = f_trial <= f_parent
    gain = (f_parent - f_trial) / f_parent
    a = gain[sel & (used == 1)]
    p_sum = gain[sel & (used == 0)].sum()
    if len(a) == 0:
        return 0.5
    A, P = a.mean(), p_sum / (len(used) - len(a))
    return 0.5 if A == 0 else float(np.clip(A / (A + P), 0.1, 0.9))


@pytest.mark.parametrize("g_archive, g_pop, fail_some", [(0.3, 0.1, False), (0.3, 0.1, True), (0.01, 0.5, False),
                                                          (0.5, 0.0, False), (0.0, 0.2, False)])
def test_archive_probability_update(g_archive, g_pop, fail_some):
    de = with_archive()
    for _ in range(5):  # a generation with both kinds of members
        de.sample_parameters()
        de.mutate()
        used = np.array(de.archive_used)
        if 0 < used.sum() < N - 1:
            break
    de.crossover()
    de.correct_bounds()
    fp = de.fitness.copy()
    ft = np.where(used == 1, fp * (1 - g_archive), fp * (1 - g_pop))
    if fail_some:
        ft[::3] = fp[::3] + 1.0
    de.trial_fitness = ft
    de.select()
    assert de.archive_prob == pytest.approx(expected_pA(used, fp, ft))


def test_archive_probability_is_reset_by_a_restart():
    de = with_archive(budget=5000, restarts=True)
    generation(de, lambda d: np.full(N, 1e-3))  # every trial wins with the same value: a restart is due
    assert de.restart_pending and de.archive_prob != 0.5
    de.initialize(sphere)
    assert de.archive_prob == 0.5


def test_archive_selection_without_archive_warns():
    with pytest.warns(UserWarning, match="archive_selection has no effect"):
        modde.ModularDE(sphere, dim=3, lb=-5, ub=5, archive_selection="ADAPTIVE")


# ---------------------------------------------------------------- pbest_exclude_until


def own_pbest_count(de, generations=40):
    from test_success_history import pbest_ranks
    order = np.argsort(de.fitness, kind="stable")
    own = 0
    for _ in range(generations):
        de.sample_parameters()
        de.mutate()
        ranks = pbest_ranks(de)
        own += sum(ranks[i] == r for r, i in enumerate(order[:2]))
    return own


@pytest.mark.parametrize("until, excluded", [(1.0, True), (0.5, False), (0.25, False)])
def test_pbest_exclude_until(until, excluded):
    de = initialized(lambda0=10, budget=18, mutation_base="TARGET", mutation_reference="PBEST",
                     pbest_sampling="FIXED", pbest_rate=0.2, pbest_exclude_until=until)
    assert 0.5 <= de.progress < 1.0
    own = own_pbest_count(de)
    assert (own == 0) if excluded else (own > 10)


def test_pbest_exclude_until_warns_without_pbest():
    with pytest.warns(UserWarning, match="pbest_exclude_until has no effect"):
        modde.ModularDE(sphere, dim=3, lb=-5, ub=5, mutation_reference="RAND", pbest_exclude_until=1.0)


# ---------------------------------------------------------------- memory rules of NL-SHADE-RSP


SHADE = dict(adaptation_method_F="SHADE", adaptation_method_CR="LSHADE", memory_size=3, F0=0.3, CR0=0.4)


@pytest.mark.parametrize("rules", ["NONE", "NL_SHADE_RSP"])
def test_memory_without_successes(rules):
    de = initialized(lambda0=N, memory_code_rules=rules, **SHADE)
    generation(de, lambda d: d.fitness + 1.0)  # no successes
    assert de.memory_index == 0
    expected = (0.5, 0.5) if rules == "NL_SHADE_RSP" else (0.3, 0.4)
    assert (de.memory_F[0], de.memory_CR[0]) == pytest.approx(expected)
    np.testing.assert_allclose(de.memory_F[1:], 0.3)


def test_terminal_reset_gives_one_half_for_zero_CRs():
    de = initialized(lambda0=N, dim=5, memory_code_rules="NL_SHADE_RSP", **SHADE)
    de.sample_parameters()
    de.CR_used = np.zeros(N)
    de.mutate()
    de.crossover()
    de.correct_bounds()
    f = de.fitness + 1.0
    f[:4] = de.fitness[:4] - 1.0
    de.trial_fitness = f
    de.select()
    de.adapt()
    assert de.memory_CR[0] == pytest.approx(0.5)  # not terminal
    generation(de, lambda d: d.fitness - 1.0)
    assert 0 < de.memory_CR[1] < 1 and de.memory_CR[1] != 0.5  # weighted Lehmer mean


def test_terminal_reset_is_a_lehmer_mean():
    de = initialized(lambda0=N, dim=5, memory_code_rules="NL_SHADE_RSP", **SHADE)
    de.sample_parameters()
    CR = np.linspace(0.1, 0.9, N)
    de.CR_used = CR
    de.mutate()
    de.crossover()
    de.correct_bounds()
    de.trial_fitness = de.fitness - 1.0  # equal improvements, equal weights
    de.select()
    de.adapt()
    assert de.memory_CR[0] == pytest.approx(np.sum(CR ** 2) / np.sum(CR))


@pytest.mark.parametrize("rules, F_method", [("NONE", "SHADE"), ("NL_SHADE_RSP", "SHADE"),
                                             ("NL_SHADE_RSP", "SHADE_MODIFIED")])
def test_memory_F_record(rules, F_method):
    # the last F drawn is recorded only with SHADE F; SHADE_MODIFIED records its sampled Fs
    record = "LAST" if (rules, F_method) == ("NL_SHADE_RSP", "SHADE") else "SAMPLED"
    de = initialized(lambda0=N, memory_code_rules=rules, shade_scale_F=1e-3,
                     **{**SHADE, "F0": 0.5, "adaptation_method_F": F_method})
    de.sample_parameters()
    F = de.F_used.copy()
    assert F.max() < 1  # untruncated
    de.mutate()
    de.crossover()
    de.correct_bounds()
    de.trial_fitness = de.fitness - np.arange(1, N + 1)  # every trial succeeds
    de.select()
    de.adapt()
    if record == "LAST":
        assert de.memory_F[0] == pytest.approx(F[-1])
    else:
        w = np.arange(1, N + 1) / np.arange(1, N + 1).sum()
        assert de.memory_F[0] == pytest.approx(np.sum(w * F ** 2) / np.sum(w * F))


# ---------------------------------------------------------------- ensembles, presets


def test_arms_with_current_to_rand_and_adaptive_archive():
    arms = [{"mutation_reference": "RAND", "mutation_reference_scale": "UNIFORM", "crossover": "NONE"},
            {"mutation_reference": "PBEST", "use_archive": True, "archive_selection": "ADAPTIVE"}]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        opt = modde.ModularDE(sphere, dim=3, lb=-5, ub=5, budget=3000, seed=1, mutation_base="TARGET",
                              ensemble=arms).run()
    assert opt.best_f < 1e-3


def test_nl_shade_rsp_preset_settings():
    s = PRESETS["NL-SHADE-RSP"].settings(10)
    assert s["lambda0"] == 300 and s["memory_size"] == 200
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the preset is free of 'no effect' warnings
        modde.ModularDE(sphere, dim=10, lb=-100, ub=100, budget=10_000, preset="NL-SHADE-RSP")


def test_nl_shade_rsp_solves_the_sphere():
    opt = modde.ModularDE(sphere, dim=5, lb=-5, ub=5, budget=30_000, seed=3, preset="NL-SHADE-RSP").run()
    assert opt.best_f < 1e-8


def test_asktell_parity_of_nl_shade_rsp():
    def batch(X):
        return np.sum(np.asarray(X) ** 2, axis=1)

    common = dict(dim=3, lb=-5.0, ub=5.0, budget=900, seed=4, **PRESETS["NL-SHADE-RSP"].settings(3))
    ref = modde.ModularDE(batch, wrap=False, vectorized=True, **common).run()
    at = modde.AskTellDE(**common)
    while not at.stop:
        X = at.ask()
        at.tell(batch(X))
    np.testing.assert_array_equal(at.population, ref.population)
