"""The "has no effect" warnings follow the registry's activity rules (active_when) and say why."""
import warnings

import pytest

import modde
from modde import _registry as R
from conftest import sphere

#: Warnings of the core about real conflicts (not activity rules); they may accompany a value.
CONFLICTS = ("mutation_ordered_donors draws its three members from the population",
             "memory_fixed_slot = LAST with memory_size = 1")


def messages(**kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        modde.ModularDE(sphere, dim=4, lb=-5, ub=5, budget=10_000, **kw)
    return [str(x.message) for x in w if issubclass(x.category, UserWarning)]


def no_effect(msgs):
    return [m for m in msgs if "has no effect" in m]


# ---------------------------------------------------------------- the message says why


def test_message_names_the_rule_and_the_current_value():
    assert messages(mutation_reference="PBEST", pbest_rate=0.1) == [
        "pbest_rate has no effect: it is used only when pbest_sampling = FIXED or LINEAR (here: RANDOM)"]


def test_message_follows_an_inactive_parent():
    msgs = no_effect(messages(pbest_sampling="LINEAR", pbest_rate_end=0.1))
    assert "pbest_sampling has no effect: it is used only when mutation_reference = PBEST (here: NONE)" in msgs
    assert ("pbest_rate_end has no effect: it is used only when pbest_sampling = LINEAR, which needs "
            "mutation_reference = PBEST (here: NONE)") in msgs


def test_message_lists_alternative_rules():
    (msg,) = no_effect(messages(memory_size=10))
    assert msg == ("memory_size has no effect: it is used only when adaptation_method_F = SHADE or "
                   "SHADE_MODIFIED (here: NONE), or adaptation_method_CR = SHADE or LSHADE (here: NONE)")


def test_numeric_value_without_crossover():
    # crossover = NONE does not use CR (this warning was missing before)
    assert no_effect(messages(crossover="NONE", CR0=0.3)) == [
        "CR0 has no effect: it is used only when crossover = BIN or EXP or BIN_EXP (here: NONE)"]


def test_values_from_a_preset_do_not_warn():
    # L-SHADE sets pbest_rate; with another p-best schedule the preset's value is unused, not wrong
    assert no_effect(messages(preset="L-SHADE", pbest_sampling="RANDOM")) == []


def test_complete_settings_report_what_they_set():
    s = modde.settings_from_dict(4, lb=-5, ub=5, memory_size=10)
    with pytest.warns(UserWarning, match="memory_size has no effect"):
        modde.ModularDE(sphere, settings=s)


# ---------------------------------------------------------------- agreement with the registry


def a_value(p, dim=4):
    """A valid value of ``p`` that differs from its default where possible."""
    if p.kind == "bool":
        return not p.default
    if p.kind == "categorical":
        return p.options[-1]
    tune = p.tune_for(dim)
    lo, hi = tune if tune is not None else (p.valid_for(dim) or (None, None))
    if p.kind == "int":
        return int(lo if lo is not None else 1) + 1
    return float(lo + hi) / 2 if lo is not None and hi is not None else 0.5


CONDITIONAL = [p for p in R.PARAMS if p.active_when and p.category != "ensemble"]


@pytest.mark.parametrize("p", CONDITIONAL, ids=lambda p: p.name)
def test_warning_iff_inactive_under_the_defaults(p):
    """A value set alone on classic DE warns exactly when the registry calls it inactive."""
    defaults = modde.settings_to_dict(modde.ModularDE(sphere, dim=4, lb=-5, ub=5, budget=10_000).settings)
    expect = not R.is_active(p, defaults)
    got = [m for m in no_effect(messages(**{p.name: a_value(p)})) if m.startswith(p.name + " ")]
    assert bool(got) == expect, got


def test_sampled_configurations_do_not_warn():
    """Every hyperparameter of a sampled configuration is active, so nothing 'has no effect'."""
    cs = modde.get_configspace(4)
    cs.seed(3)
    for config in cs.sample_configuration(200):
        msgs = [m for m in no_effect(messages(config=config)) if not m.startswith(CONFLICTS)]
        assert msgs == [], (dict(config), msgs)
