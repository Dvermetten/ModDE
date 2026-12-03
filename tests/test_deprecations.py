"""Deprecated names (1.0 settings and presets) and accepted option aliases."""
import warnings

import pytest

import modde
from conftest import sphere


def make(**kw):
    return modde.ModularDE(sphere, dim=3, lb=-5, ub=5, **kw)


# ---------------------------------------------------------------- deprecated setting names


def test_eigenvalue_crossover_is_eigen_crossover():
    with pytest.warns(FutureWarning, match="eigenvalue_crossover is deprecated.*use eigen_crossover"):
        opt = make(eigenvalue_crossover=True)
    assert opt.settings.modules.eigen_crossover is True


@pytest.mark.parametrize("value, caps", [(True, "JSO"), (False, "NONE")])
def test_use_jso_caps_is_parameter_caps(value, caps):
    with pytest.warns(FutureWarning, match="use_jso_caps is deprecated"):
        opt = make(use_jso_caps=value)
    assert opt.settings.modules.parameter_caps.name == caps


def test_old_and_new_name_together_is_an_error():
    with pytest.raises(ValueError, match="deprecated name of parameter_caps"):
        make(use_jso_caps=True, parameter_caps="ILSHADE")


def test_deprecated_names_in_a_configuration_and_in_ensemble_arms():
    with pytest.warns(FutureWarning, match="use_jso_caps"):
        opt = make(config={"use_jso_caps": True, "adaptation_method_CR": "SHADE"})
    assert opt.settings.modules.parameter_caps.name == "JSO"
    with pytest.warns(FutureWarning, match="ensemble arm 1: eigenvalue_crossover"):
        opt = make(ensemble=[{}, {"eigenvalue_crossover": True}])
    assert opt.settings.ensemble[1].modules.eigen_crossover is True


def test_deprecated_names_in_settings_from_dict():
    with pytest.warns(FutureWarning, match="eigenvalue_crossover"):
        s = modde.settings_from_dict(3, lb=-5, ub=5, eigenvalue_crossover=True)
    assert s.modules.eigen_crossover is True


def test_current_names_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make(eigen_crossover=True, parameter_caps="ILSHADE", adaptation_method_CR="SHADE")


# ---------------------------------------------------------------- option aliases


def test_lshade_is_accepted_for_F():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        opt = make(adaptation_method_F="lshade")
    assert opt.settings.modules.adaptation_method_F.name == "SHADE"


# ---------------------------------------------------------------- deprecated presets


@pytest.mark.parametrize("name, successor", [("JADE-like", "JADE"), ("jSO-like", "jSO")])
def test_superseded_presets(name, successor):
    assert name not in modde.preset_names() and successor in modde.preset_names()
    assert name not in modde.get_presets(5)
    with pytest.warns(FutureWarning, match=f"preset '{name}' is deprecated.*{successor}"):
        opt = make(preset=name)
    assert opt.settings.modules.mutation_reference.name == "PBEST"
