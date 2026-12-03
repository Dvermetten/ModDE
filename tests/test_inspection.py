"""Seeing what a run does: describe(), active settings, reprs, attribute listing, the ask-tell
state and the configuration of a run."""
import warnings

import numpy as np
import pytest

import modde
from conftest import sphere


def make(**kw):
    kw.setdefault("budget", 2000)
    return modde.ModularDE(sphere, dim=3, lb=-5, ub=5, **kw)


# ---------------------------------------------------------------- settings of a run


def test_active_only_leaves_out_unused_settings():
    full = make().settings_dict()
    active = make().settings_dict(active_only=True)
    assert "archive_rate" in full and "archive_rate" not in active
    assert "ensemble_window" not in active and "jde_tau_F" not in active
    assert active["mutation_base"] == "RAND" and active["CR0"] == 0.9
    active = make(preset="L-SHADE").settings_dict(active_only=True)
    assert active["archive_rate"] == 2.6 and active["pbest_rate"] == 0.11 and "pbest_rate_max" not in active


def test_user_only_has_only_what_was_set():
    assert set(make(lambda0=12).settings_dict(user_only=True)) == {"lb", "ub", "seed", "budget", "lambda0"}


def test_describe_groups_settings_with_their_source():
    text = make(preset="L-SHADE", pbest_rate=0.2).describe()
    assert text.splitlines()[0] == "ModularDE, d = 3, preset L-SHADE"
    lines = {line.split("(")[0].strip(): line for line in text.splitlines()}
    assert lines["pbest_rate = 0.2"].endswith("(user)")
    assert lines["archive_rate = 2.6"].endswith("(preset)")
    assert lines["bound_correction = HVB"].endswith("(preset)")
    assert lines["crossover = BIN"].endswith("(default)")
    assert lines["pbest_rate_end = 0.1"].endswith("(derived)") if "pbest_rate_end = 0.1" in lines else True
    assert "Mutation" in text and "archive_content" in text and "jde_tau_F" not in text


def test_describe_lists_what_ensemble_arms_change():
    text = make(ensemble=[{"mutation_base": "TARGET", "mutation_reference": "PBEST"}, {}]).describe()
    assert "arm 0: mutation_base = TARGET, mutation_reference = PBEST" in text
    assert "arm 1: the run's operators" in text


def test_describe_of_asktell():
    assert modde.AskTellDE(3, -5, 5, preset="jDE").describe().startswith("AskTellDE, d = 3, preset jDE")


def test_readable_settings_and_modules():
    s = make(mutation_base="TARGET", lambda0=12).settings
    text = repr(s)
    assert text.startswith("Settings(dim=3, ") and "lambda0=12" in text and "mutation_base='TARGET'" in text
    assert "lb=-5.0" in text
    assert repr(s.modules) == "Modules(mutation_base=TARGET)"
    assert repr(modde.Modules()) == "Modules() [classic DE/rand/1/bin]"


def test_module_options_read_from_settings():
    s = make(mutation_base="TARGET").settings
    assert s.mutation_base == s.modules.mutation_base
    with pytest.raises(AttributeError, match="no attribute 'nonsense'"):
        s.nonsense


# ---------------------------------------------------------------- state


def test_dir_lists_the_state():
    names = dir(make())
    for name in ("population", "fitness", "archive", "memory_F", "lambda_", "describe", "restarts"):
        assert name in names


def test_new_tracked_attributes():
    opt = make(restarts=True, use_archive=True, archive_selection="ADAPTIVE",
               mutation_base="TARGET", mutation_reference="PBEST").run()
    assert opt.restarts == opt.core.stats.restarts
    assert 0 <= opt.success_rate <= 1 and 0.1 <= opt.archive_prob <= 0.9
    from modde._common import TRACKED
    for name in ("restarts", "success_rate", "archive_prob"):
        assert name in TRACKED


def test_asktell_does_not_forward_methods():
    at = modde.AskTellDE(3, -5, 5, budget=300)
    with pytest.raises(AttributeError, match="evaluate with ask\\(\\) and tell\\(\\)"):
        at.run(sphere)
    with pytest.raises(AttributeError):
        at.mutate()
    assert at.core.stats.evaluations == 0
    X = at.ask()
    at.tell([sphere(x) for x in X])
    assert at.population.shape == (len(X), 3) and at.lambda_ == len(X)  # state is still available
    with pytest.raises(AttributeError, match="read-only"):
        at.population = np.zeros((len(X), 3))
    assert "population" in dir(at) and "run" not in dir(at) and "ask" in dir(at)
    assert at.settings_dict(user_only=True)["budget"] == 300


# ---------------------------------------------------------------- configurations


def test_config_from_settings_warns_about_what_it_leaves_out():
    opt = make(ensemble=[{"mutation_base": "BEST"}, {}], lambda_min=5, population_reduction="LINEAR")
    with pytest.warns(UserWarning, match="left out: ensemble, lambda_min"):
        config = modde.config_from_settings(opt.settings)
    assert config["population_reduction"] == "LINEAR"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        modde.config_from_settings(make(preset="L-SHADE").settings)


def test_fmin_default_budget():
    res = modde.fmin(sphere, dim=2, lb=-5, ub=5, seed=1)
    assert res.evaluations == 20_000


# ---------------------------------------------------------------- documentation of the state


def _section(start, end):
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "docs" / "concepts.md").read_text(encoding="utf-8")
    return text.split(start)[1].split(end)[0]


def test_state_reference_lists_every_core_property():
    import re
    from modde import _core
    listed = set(re.findall(r"`(\w+)`", _section("### State reference", "## Problems and budget")))
    props = {n for n in dir(_core.ModularDE) if isinstance(getattr(_core.ModularDE, n), property)}
    assert props <= listed, sorted(props - listed)


def test_tracked_attributes_are_documented():
    import re
    from modde._common import TRACKED
    listed = set(re.findall(r"`(\w+)`", _section("## Tracked attributes", "## Ask-tell")))
    assert set(TRACKED) <= listed, sorted(set(TRACKED) - listed)


def test_priors_record_their_source():
    from modde._priors import SOURCE
    assert modde.get_configspace(3, priors=True).meta["modde_priors"] == SOURCE
    assert modde.get_configspace(3, priors={("restarts", True): 0.1}).meta["modde_priors"] == "user mapping"
    assert "modde_priors" not in modde.get_configspace(3).meta
