"""Short descriptions of modules and settings, and the simplified configuration space."""
import io
import re

import numpy as np
import pytest
from ConfigSpace import ConfigurationSpace

import modde
from modde import _registry as R
from modde._info import MODULE_INFO, SETTING_INFO
from conftest import sphere


# ---------------------------------------------------------------- info texts


def test_every_setting_and_module_has_one_text():
    assert set(SETTING_INFO) == {p.name for p in R.PARAMS}
    assert set(MODULE_INFO) == set(R.CATEGORY_TITLES)


@pytest.mark.parametrize("name,text", sorted({**SETTING_INFO, **{f"module {k}": v for k, v in MODULE_INFO.items()}}.items()))
def test_texts_are_short_plain_sentences(name, text):
    assert text.isascii() and "\n" not in text, name
    assert 20 <= len(text) <= 240, (name, len(text))
    assert text.endswith("."), name
    assert not re.search(r"\b(D-[A-Z]\d|KI-\d)", text), name  # no internal decision codes


def test_info_functions():
    assert modde.setting_info("use_archive") == SETTING_INFO["use_archive"] == R.BY_NAME["use_archive"].info
    assert modde.setting_info("eigenvalue_crossover") == SETTING_INFO["eigen_crossover"]  # deprecated name
    assert modde.setting_info() == SETTING_INFO
    assert modde.module_info("crossover") == MODULE_INFO["crossover"]
    assert list(modde.module_info()) == list(R.CATEGORY_TITLES)
    with pytest.raises(ValueError, match="unknown setting"):
        modde.setting_info("nope")
    with pytest.raises(ValueError, match="unknown module"):
        modde.module_info("nope")


def test_configspace_carries_the_texts():
    cs = modde.get_configspace(5)
    for hp in cs.values():
        p = R.BY_NAME[hp.name]
        assert hp.meta == {"module": p.category, "info": SETTING_INFO[hp.name]}
    modules = cs.meta["modde_modules"]
    assert set(modules) == {R.BY_NAME[hp.name].category for hp in cs.values()}
    assert modules["mutation"] == {"title": "Mutation", "info": MODULE_INFO["mutation"]}
    assert cs.meta["modde_space"] == "full"
    assert modde.get_configspace(5, priors=True).meta["modde_priors"]  # merged with the priors' record


def test_hyperparameter_texts_survive_json():
    cs = modde.get_configspace(5)
    buf = io.StringIO()
    cs.to_json(buf)
    again = ConfigurationSpace.from_json(io.StringIO(buf.getvalue()))
    assert all(again[hp.name].meta == hp.meta for hp in cs.values())


# ---------------------------------------------------------------- simplified space


def test_simplified_names_are_settings_with_their_parents():
    assert len(set(R.SIMPLIFIED)) == len(R.SIMPLIFIED)
    for name in R.SIMPLIFIED:
        p = R.BY_NAME[name]
        assert p.group is not None and (p.is_module or p.tune is not None), name
        assert not p.fidelity, name
        for c in p.active_when:
            assert c.parent in R.SIMPLIFIED, (name, c.parent)


def test_simplified_space_is_part_of_the_full_space():
    full = modde.get_configspace(6)
    simple = modde.get_configspace(6, simplified=True)
    assert {hp.name for hp in simple.values()} == set(R.SIMPLIFIED)
    for hp in simple.values():
        assert hp == full[hp.name]
    assert simple.meta["modde_space"] == "simplified"
    assert set(simple.meta["modde_modules"]) < set(full.meta["modde_modules"])
    default = dict(simple.get_default_configuration())
    assert default == {k: v for k, v in dict(full.get_default_configuration()).items() if k in default}
    assert {str(c) for c in simple.conditions} <= {str(c) for c in full.conditions}


def test_simplified_space_groups():
    names = {hp.name for hp in modde.get_configspace(4, simplified=True, add_popsize=False,
                                                     add_initial_FCR=False, add_module_params=False).values()}
    assert names == {n for n in R.SIMPLIFIED if R.BY_NAME[n].group == "modules"}


def test_simplified_configurations_run():
    cs = modde.get_configspace(4, simplified=True)
    cs.seed(3)
    for config in cs.sample_configuration(30):
        res = modde.fmin(sphere, budget=400, dim=4, lb=-5, ub=5, seed=1, config=config)
        assert np.isfinite(res.f)
        assert dict(modde.config_from_settings(res.optimizer.settings, cs)) == dict(config)


def test_irace_simplified(tmp_path):
    files = modde.irace.write_irace_files(tmp_path, 4, simplified=True, include_presets=False)
    lines = [ln for ln in files["parameters"].read_text().splitlines() if ln and not ln.startswith("#")]
    assert len(lines) == len(R.SIMPLIFIED)
