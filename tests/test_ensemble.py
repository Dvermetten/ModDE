"""Operator ensembles (Phase 6, M6.5): dev/spec/ensemble.md."""
import warnings

import numpy as np
import pytest

import modde
from conftest import make_de, sphere

ARMS = [{"mutation_base": "TARGET", "mutation_reference": "PBEST", "use_archive": True},
        {"mutation_base": "RAND"},
        {"mutation_base": "RAND", "mutation_n_comps": 2, "crossover": "EXP"}]


def generation(de, f=sphere):
    """One generation with the split API; returns the parents' fitness before selection."""
    de.sample_parameters()
    de.mutate()
    de.crossover()
    de.correct_bounds()
    de.evaluate(f)
    f_old = np.array(de.fitness, copy=True)
    de.select()
    return f_old


def started(**kw):
    kw.setdefault("ensemble", ARMS)
    de = make_de(**kw)
    de.initialize(sphere)
    return de


# ---------------------------------------------------------------- arms and their operators


def test_arms_inherit_the_run_and_resolve():
    de = make_de(dim=4, ensemble=ARMS, pbest_rate=0.2, adaptation_method_F="SHADE")
    arms = de.settings.ensemble
    assert len(arms) == 3 and all(a.resolved for a in arms)
    assert arms[0].modules.mutation_reference == modde.MutationReference.PBEST
    assert arms[1].modules.mutation_reference == modde.MutationReference.NONE
    assert all(a.modules.adaptation_method_F == modde.AdaptationF.SHADE for a in arms)  # inherited
    assert arms[0].pbest_rate == 0.2 and arms[0].seed == de.settings.seed
    assert all(a.lambda0 == de.settings.lambda0 and a.budget == de.settings.budget for a in arms)


def test_every_individual_uses_its_arms_mutation():
    # arm 0: best/1, arm 1: target/1, constant F
    de = started(dim=4, lambda0=30, F0=0.5,
                 ensemble=[{"mutation_base": "BEST"}, {"mutation_base": "TARGET"}])
    de.sample_parameters()
    de.mutate()
    X, V, arm = de.population, de.donors, np.asarray(de.arm_of)
    assert set(arm) == {0, 1}
    best = int(np.argmin(de.fitness))
    for i, parents in enumerate(de.last_parents):
        r1, r2 = parents[-2:]
        base = X[best] if arm[i] == 0 else X[i]
        np.testing.assert_allclose(V[i], base + 0.5 * (X[r1] - X[r2]), atol=1e-12)


def test_arm_F_CR_settings_are_used_per_arm():
    de = started(dim=4, lambda0=40, ensemble=[{"F0": 0.3, "CR0": 0.1}, {"F0": 0.8, "CR0": 0.7}])
    for _ in range(3):
        generation(de)
        arm = np.asarray(de.arm_of)
        np.testing.assert_array_equal(de.F_used, np.where(arm == 0, 0.3, 0.8))
        np.testing.assert_array_equal(de.CR_used, np.where(arm == 0, 0.1, 0.7))


def test_crossover_decision_per_arm():
    de = started(dim=6, lambda0=40, ensemble=[{"crossover": "EXP"}, {"crossover": "BIN"}], CR0=0.0)
    de.sample_parameters()
    de.mutate()
    de.crossover()
    arm, X, V, U = np.asarray(de.arm_of), de.population, de.donors, de.trials
    for i in range(de.lambda_):
        taken = np.flatnonzero(U[i] != X[i])
        assert len(taken) <= 1  # CR = 0: one coordinate (j_rand or the block of length 1)
        np.testing.assert_array_equal(U[i][taken], V[i][taken])


def test_per_arm_memories_learn_from_their_own_successes():
    arms = [{"adaptation_method_F": "SHADE", "adaptation_method_CR": "SHADE"},
            {"adaptation_method_F": "SHADE", "adaptation_method_CR": "SHADE", "F0": 0.9, "memory_size": 3}]
    de = started(dim=5, lambda0=30, ensemble=arms)
    mems0 = de.arm_memories
    assert len(mems0[0]["F"]) == 6 and len(mems0[1]["F"]) == 3
    assert np.all(mems0[1]["F"] == 0.9)
    for _ in range(5):
        generation(de)
        arm = np.asarray(de.arm_of)
        S = np.asarray(de.success["S"], dtype=int)
        before = [m["index"] for m in de.arm_memories]
        de.adapt()
        after = [m["index"] for m in de.arm_memories]
        for k in (0, 1):
            moved = after[k] != before[k]
            assert moved == bool(np.any(arm[S] == k)), (k, before, after)
            if moved:  # the new value is the Lehmer mean of this arm's successful F (weighted)
                Fk = np.asarray(de.success["S_F"])[arm[S] == k]
                w = np.asarray(de.success["delta_f"])[arm[S] == k]
                w = w / w.sum()
                assert de.arm_memories[k]["F"][before[k]] == pytest.approx(np.sum(w * Fk ** 2) / np.sum(w * Fk))
    np.testing.assert_array_equal(de.memory_F, 0.5)  # the run's memory is unused


def test_shared_F_CR_uses_the_run_memory():
    de = started(dim=5, lambda0=30, ensemble=ARMS, ensemble_shared_FCR=True,
                 adaptation_method_F="SHADE", adaptation_method_CR="SHADE")
    for _ in range(5):
        generation(de)
        de.adapt()
    assert de.memory_index > 0
    assert all(m["index"] == 0 for m in de.arm_memories)


def test_archive_is_kept_if_one_arm_uses_it():
    de = started(dim=5, lambda0=30)
    for _ in range(5):
        generation(de)
        de.adapt()
    assert len(de.archive) > 0


def test_lambda_min_and_size_checks_use_every_arm():
    s = make_de(dim=5, ensemble=[{"mutation_n_comps": 3}, {}], population_reduction="LINEAR").settings
    assert s.lambda_min == 8  # rand/3: 7 parents besides the target
    with pytest.raises(ValueError, match="too small"):
        make_de(dim=5, lambda0=6, ensemble=[{"mutation_n_comps": 3}, {}])


# ---------------------------------------------------------------- assignment


def test_roulette_frequencies():
    de = started(dim=3, lambda0=200, ensemble_credit="NONE")
    counts = np.zeros(3)
    for _ in range(50):
        de.sample_parameters()
        counts += np.bincount(de.arm_of, minlength=3)
    np.testing.assert_allclose(counts / counts.sum(), 1 / 3, atol=0.02)


@pytest.mark.parametrize("assignment", ["SUS", "SHARES"])
def test_sus_and_shares_give_exact_counts_with_random_members(assignment):
    de = started(dim=3, lambda0=31, ensemble_credit="NONE", ensemble_assignment=assignment)
    seen = []
    for _ in range(10):
        de.sample_parameters()
        counts = np.bincount(de.arm_of, minlength=3)
        assert sorted(counts) == [10, 10, 11]
        seen.append(tuple(de.arm_of))
    assert len(set(seen)) > 1  # the members change


def test_shares_largest_remainder_with_reward():
    de = started(dim=3, lambda0=25, ensemble_credit="REWARD", ensemble_assignment="SHARES")
    de.sample_parameters()
    np.testing.assert_allclose(de.arm_shares, [0.6, 0.2, 0.2])
    assert list(np.bincount(de.arm_of, minlength=3)) == [15, 5, 5]


# ---------------------------------------------------------------- credit


def per_arm(de, f_old):
    arm = np.asarray(de.arm_of)
    W = np.asarray(de.success["W"])
    f_new = de.fitness
    gain = np.where(f_new < f_old, f_old - f_new, 0.0)
    rel = np.where(np.abs(f_old) > 0, gain / np.abs(f_old), 0.0)
    K = 3
    return (np.bincount(arm, minlength=K).astype(float), np.bincount(arm, weights=W, minlength=K),
            np.bincount(arm, weights=rel, minlength=K), np.bincount(arm, weights=gain, minlength=K))


def test_success_rate_credit_follows_sade():
    window, eps = 4, 0.01
    de = started(dim=4, lambda0=30, ensemble_window=window)
    history = []
    for g in range(10):
        f_old = generation(de)
        trials, selected, _, _ = per_arm(de, f_old)
        history = (history + [(trials, selected)])[-window:]
        if g + 1 < window:
            np.testing.assert_allclose(de.arm_shares, 1 / 3)
        else:
            t = sum(h[0] for h in history)
            s = sum(h[1] for h in history)
            score = np.where(t > 0, s / np.maximum(t, 1), 0.0) + eps
            np.testing.assert_allclose(de.arm_shares, score / score.sum(), rtol=1e-12)
        de.adapt()


def test_improvement_credit_follows_imode():
    de = started(dim=4, lambda0=30, ensemble_credit="IMPROVEMENT")
    checked = 0
    for _ in range(15):
        f_old = generation(de)
        trials, _, rel, _ = per_arm(de, f_old)
        S = rel / np.maximum(trials, 1)
        if np.all(S > 0):
            expected = np.clip(S / S.sum(), 0.1, 0.9)
            checked += 1
        else:
            expected = np.full(3, 1 / 3)
        np.testing.assert_allclose(de.arm_shares, expected, rtol=1e-9)
        de.adapt()
    assert checked > 0


def test_reward_credit_follows_mpede():
    window = 3
    de = started(dim=4, lambda0=30, ensemble_credit="REWARD", ensemble_assignment="SHARES", ensemble_window=window)
    imp, tri = np.full(3, 0.1), np.ones(3)
    leader = 0
    for g in range(12):
        f_old = generation(de)
        trials, _, _, gain = per_arm(de, f_old)
        imp, tri = imp + gain, tri + trials
        if (g + 1) % window == 0:
            ratio = imp / tri
            assert np.sum(ratio == ratio.max()) == 1  # no tie in this run
            leader = int(np.argmax(ratio))
            imp, tri = np.full(3, 0.1), np.ones(3)
        expected = np.full(3, 0.2)
        expected[leader] = 0.6
        np.testing.assert_allclose(de.arm_shares, expected)
        de.adapt()


def test_restart_resets_the_shares():
    # With window 1 the shares are uniform again after a generation without improvement, so the
    # restart can fall on uniform shares; which seed avoids that depends on the platform's libm.
    for seed in range(2, 12):
        opt = modde.ModularDE(sphere, dim=2, lb=-5, ub=5, budget=4000, seed=seed, ensemble=ARMS, lambda0=20,
                              ensemble_credit="IMPROVEMENT", restarts=True, restart_tol=1e-3)
        while opt.step():
            if opt.core.restart_pending:
                break
        if opt.core.restart_pending and not np.allclose(opt.core.arm_shares, 1 / 3):
            break
    else:
        pytest.fail("no seed reached a restart with non-uniform shares")
    opt.initialize()
    assert opt.core.stats.restarts == 1
    np.testing.assert_allclose(opt.core.arm_shares, 1 / 3)


# ---------------------------------------------------------------- settings, warnings, errors


@pytest.mark.parametrize("credit, window, floor", [("SUCCESS_RATE", 50, 0.01), ("IMPROVEMENT", 1, 0.1),
                                                    ("REWARD", 20, 0.2), ("NONE", 1, 0.1)])
def test_defaults_per_credit_rule(credit, window, floor):
    s = make_de(dim=3, ensemble=ARMS, ensemble_credit=credit).settings
    assert s.ensemble_window == window and s.ensemble_floor == pytest.approx(floor)


@pytest.mark.parametrize("kw, match", [
    ({"ensemble": [{}]}, "at least 2 arms"),
    ({"ensemble": [{"bound_correction": "MIRROR"}, {}]}, "whole run"),
    ({"ensemble": [{"lambda0": 20}, {}]}, "whole run"),
    ({"ensemble": [{"archive_rate": 2.0}, {}]}, "whole run"),
    ({"ensemble": [{"F0": 0.3}, {}], "ensemble_shared_FCR": True}, "shared"),
    ({"ensemble": [{"adaptation_method_F": "JDE"}, {}], "ensemble_shared_FCR": True}, "shared"),
    ({"ensemble": ARMS, "ensemble_credit": "REWARD", "ensemble_floor": 0.4}, "at most 1"),
    ({"ensemble": ARMS, "ensemble_credit": "IMPROVEMENT", "ensemble_floor": 0.6}, "at most 0.5"),
    ({"ensemble": [{"foo": 1}, {}]}, "ensemble arm 0: unknown setting"),
    ({"ensemble": [{"ensemble": []}, {}]}, "cannot be set here"),
    ({"ensemble": "abc"}, "list of dicts"),
])
def test_errors(kw, match):
    with pytest.raises(ValueError, match=match):
        modde.ModularDE(sphere, dim=3, lb=-5, ub=5, budget=1000, **kw)


ARM_CATEGORIES = {"mutation", "crossover", "adaptation"}


@pytest.mark.parametrize("p", [p for p in modde._registry.PARAMS if p.is_module and p.name != "track_evaluations"],
                         ids=lambda p: p.name)
def test_every_module_is_an_arm_or_a_run_setting(p):
    """Guards the C++ lists of arm and run settings (settings.cpp) against new modules."""
    value = p.options[1] if p.kind == "categorical" else not p.default
    kw = dict(dim=3, lb=-5, ub=5, budget=1000, ensemble=[{p.name: value}, {}])
    arm_level = p.category in ARM_CATEGORIES or p.name in ("use_archive", "archive_selection")
    if arm_level:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            modde.ModularDE(sphere, **kw)
    else:
        with pytest.raises(ValueError, match="whole run"):
            modde.ModularDE(sphere, **kw)


def warns(**kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        modde.ModularDE(sphere, dim=3, lb=-5, ub=5, budget=1000, **kw)
    return [str(x.message) for x in w]


def test_warnings():
    # a run value an arm uses is active
    assert warns(ensemble=ARMS, pbest_rate=0.2, pbest_sampling="FIXED") == []
    # ... and inactive if no arm uses it
    assert any("pbest_rate has no effect" in m for m in warns(ensemble=ARMS[1:], pbest_rate=0.2))
    # an arm's own inactive options
    msgs = warns(ensemble=[{"pbest_rate": 0.2}, {"pbest_sampling": "FIXED"}])
    assert "ensemble arm 0: pbest_rate has no effect with the current modules" in msgs
    assert "ensemble arm 1: pbest_sampling has no effect with the current modules" in msgs
    # ensemble options without an ensemble
    assert any("ensemble_credit has no effect without an ensemble" in m for m in warns(ensemble_credit="REWARD"))
    assert any("ensemble_window has no effect" in m for m in warns(ensemble_window=5))
    assert warns(ensemble=ARMS, ensemble_window=5) == []


def test_settings_round_trip():
    opt = modde.ModularDE(sphere, dim=3, lb=-5, ub=5, budget=1000, seed=5, ensemble=ARMS,
                          ensemble_credit="REWARD")
    d = opt.settings_dict(user_only=True)
    assert d["ensemble"] == [ARMS[0], {}, {"mutation_n_comps": 2, "crossover": "EXP"}]
    again = modde.ModularDE(sphere, dim=3, **d).run()
    np.testing.assert_array_equal(again.core.population, opt.run().core.population)


def test_asktell_parity():
    def batch(X):
        return np.sum(np.asarray(X) ** 2, axis=1)

    common = dict(dim=3, lb=-5.0, ub=5.0, budget=900, seed=4, ensemble=ARMS, ensemble_credit="IMPROVEMENT",
                  adaptation_method_F="SHADE", adaptation_method_CR="SHADE")
    ref = modde.ModularDE(batch, wrap=False, vectorized=True, **common).run()
    at = modde.AskTellDE(**common)
    while not at.stop:
        at.tell(batch(at.ask()))
    np.testing.assert_array_equal(at.population, ref.population)


@pytest.mark.parametrize("credit", ["SUCCESS_RATE", "IMPROVEMENT", "REWARD", "NONE"])
@pytest.mark.parametrize("assignment", ["ROULETTE", "SUS", "SHARES"])
def test_ensembles_solve_the_sphere(credit, assignment):
    opt = modde.ModularDE(sphere, dim=5, lb=-5, ub=5, budget=20000, seed=3, ensemble=ARMS, lambda0=40,
                          ensemble_credit=credit, ensemble_assignment=assignment,
                          adaptation_method_F="SHADE", adaptation_method_CR="SHADE").run()
    assert opt.best_f < 1e-8
