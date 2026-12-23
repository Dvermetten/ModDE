"""Findings of the pre-release review of 1.1: configuration-space activity, presets in a restricted
space, default seeds, and the CR_memory_mean statistic."""
import warnings

import numpy as np
import pytest

import modde


def sphere(x):
    return float(np.sum(np.asarray(x) ** 2))


@pytest.mark.parametrize("dim", [2, 10])
def test_sampled_configurations_have_no_unused_settings(dim):
    """F0 is not offered with SUCCESS_RATE F, memory_fixed_slot needs SHADE F or SHADE/LSHADE CR,
    and ordered donors are not offered together with an (unused) archive."""
    cs = modde.get_configspace(dim)
    cs.seed(1)
    for config in cs.sample_configuration(500):
        c = dict(config)
        if c["adaptation_method_F"] == "SUCCESS_RATE":
            assert "F0" not in c
        if "memory_fixed_slot" in c:
            assert c["adaptation_method_F"] == "SHADE" or c.get("adaptation_method_CR") in ("SHADE", "LSHADE")
        if c.get("mutation_ordered_donors"):
            assert not c["use_archive"]
        if c.get("memory_code_rules") == "NL_SHADE_RSP":
            assert "memory_terminal_CR" not in c


def test_no_ordered_donor_archive_warning_when_sampling():
    cs = modde.get_configspace(5)
    cs.seed(2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for config in cs.sample_configuration(300):
            modde.ModularDE(sphere, dim=5, lb=-5, ub=5, budget=100_000, config=config)
    assert not [w for w in caught if "mutation_ordered_donors" in str(w.message)]


def test_presets_left_out_of_a_restricted_space():
    cs = modde.get_configspace(10, simplified=True)
    with pytest.warns(UserWarning, match="presets left out.*NL-SHADE-RSP"):
        presets = modde.get_presets(10, cs)
    assert "DE" in presets and "NL-SHADE-RSP" not in presets
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        full = modde.get_presets(10)  # the full space holds every preset
    assert "NL-SHADE-RSP" in full


def test_default_seeds_are_exact_as_floats():
    for _ in range(50):
        seed = modde.ModularDE(sphere, dim=2, lb=-5, ub=5, budget=40).core.settings.seed
        assert seed < 2 ** 53 and int(float(seed)) == seed


def test_log_to_warns_about_inexact_seeds(tmp_path):
    with pytest.warns(UserWarning, match="not exact in the ioh log"):
        modde.ModularDE(sphere, dim=2, lb=-5, ub=5, budget=40, seed=2 ** 60, log_to=tmp_path / "log").run()


def test_CR_memory_mean_counts_numeric_terminal_values_as_zero():
    opt = modde.ModularDE(sphere, dim=3, lb=-5, ub=5, budget=300, preset="jSO", seed=3)
    opt.run()
    M = np.asarray(opt.core.memory_CR)
    expected = np.mean(np.where(np.isnan(M) | (M < 0), 0.0, M))
    assert opt.CR_memory_mean == pytest.approx(expected)
    assert opt.CR_memory_mean >= 0
