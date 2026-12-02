"""Cases of the regression snapshot (see tools/make_regression_snapshot.py)."""
from __future__ import annotations

import sys

import ioh

import modde
from modde import _core
from modde import _registry as R

DIM, BUDGET, SEED = 2, 200, 42


def _single_options():
    out = {}
    for p in R.PARAMS:
        if p.kind == "categorical" and p.group == "modules":
            for option in p.options[1:]:
                out[f"{p.name}={option}"] = {p.name: option}
        elif p.kind == "bool" and p.group == "modules":
            value = not p.default  # the non-default value
            out[f"{p.name}={value}"] = {p.name: value}
    out["mutation_n_comps=2"] = {"mutation_n_comps": 2}
    out["mutation_reference=PBEST,pbest_sampling=FIXED"] = {"mutation_reference": "PBEST",
                                                            "pbest_sampling": "FIXED"}
    # M6.3: options that are inactive on their own
    out["mutation_reference=PBEST,pbest_sampling=SUCCESS_RATE"] = {"mutation_reference": "PBEST",
                                                                   "pbest_sampling": "SUCCESS_RATE"}
    out["donor_selection=LINEAR_RANK,use_archive=True"] = {"donor_selection": "LINEAR_RANK", "use_archive": True}
    out["donor_selection=EXP_RANK,donor_selection_roles=R1,use_archive=True"] = {
        "donor_selection": "EXP_RANK", "donor_selection_roles": "R1", "use_archive": True}
    out["adaptation_method_CR=LSHADE,memory_CR_record=ACTUAL"] = {"adaptation_method_CR": "LSHADE",
                                                                 "memory_CR_record": "ACTUAL"}
    out["adaptation_method_F=SHADE,memory_fixed_slot=EXTRA"] = {"adaptation_method_F": "SHADE",
                                                               "memory_fixed_slot": "EXTRA"}
    # M6.4: crossover options that are inactive on their own
    out["crossover=EXP,crossover_exp_wrap=False"] = {"crossover": "EXP", "crossover_exp_wrap": False}
    out["crossover=BIN_EXP,crossover_bin_CR=RAMP"] = {"crossover": "BIN_EXP", "crossover_bin_CR": "RAMP"}
    out["eigenvalue_crossover=True,eigen_crossover_subset=BEST,eigen_crossover_prob=0.4"] = {
        "eigenvalue_crossover": True, "eigen_crossover_subset": "BEST", "eigen_crossover_prob": 0.4}
    out["eigenvalue_crossover=True,eigen_crossover_subset=NEAREST_BEST"] = {
        "eigenvalue_crossover": True, "eigen_crossover_subset": "NEAREST_BEST"}
    out["adaptation_method_CR=SHADE,CR_sorting=True"] = {"adaptation_method_CR": "SHADE", "CR_sorting": True}
    # M6.5: operator ensembles (short windows for the small budget)
    arms = [{"mutation_base": "TARGET", "mutation_reference": "PBEST", "use_archive": True},
            {"mutation_n_comps": 2, "crossover": "EXP"}, {"mutation_base": "BEST"}]
    shade = [dict(a, adaptation_method_F="SHADE", adaptation_method_CR="SHADE") for a in arms]
    out["ensemble,credit=SUCCESS_RATE,window=2"] = {"ensemble": arms, "ensemble_window": 2}
    out["ensemble,credit=IMPROVEMENT,assignment=SUS,shared_FCR"] = {
        "ensemble": arms, "ensemble_credit": "IMPROVEMENT", "ensemble_assignment": "SUS",
        "ensemble_shared_FCR": True, "adaptation_method_F": "SHADE", "adaptation_method_CR": "SHADE"}
    out["ensemble,credit=REWARD,assignment=SHARES,window=2,own_SHADE"] = {
        "ensemble": shade, "ensemble_credit": "REWARD", "ensemble_assignment": "SHARES", "ensemble_window": 2}
    out["ensemble,credit=NONE"] = {"ensemble": arms, "ensemble_credit": "NONE"}
    # M6.6: small operators and NL-SHADE-RSP's rules that are inactive on their own
    to_rand = {"mutation_base": "TARGET", "mutation_reference": "RAND", "crossover": "NONE"}
    out["current-to-rand,mutation_reference_scale=UNIFORM"] = {**to_rand, "mutation_reference_scale": "UNIFORM"}
    out["current-to-rand,mutation_reference_scale=UNIFORM_PER_COORDINATE"] = {
        **to_rand, "mutation_reference_scale": "UNIFORM_PER_COORDINATE"}
    out["mutation_reference=PBEST,mutation_ordered_donors=True"] = {
        "mutation_base": "TARGET", "mutation_reference": "PBEST", "mutation_ordered_donors": True}
    out["use_archive=True,archive_selection=ADAPTIVE"] = {"use_archive": True, "archive_selection": "ADAPTIVE"}
    out["donor_selection=EXP_RANK,donor_selection_roles=R2,use_archive=True,archive_selection=ADAPTIVE"] = {
        "donor_selection": "EXP_RANK", "donor_selection_roles": "R2", "use_archive": True,
        "archive_selection": "ADAPTIVE"}
    out["mutation_reference=PBEST,pbest_exclude_target=True,pbest_exclude_until=1.0"] = {
        "mutation_reference": "PBEST", "pbest_exclude_target": True, "pbest_exclude_until": 1.0}
    nl_memory = {"adaptation_method_F": "SHADE", "adaptation_method_CR": "LSHADE"}
    out["LSHADE,memory_terminal_CR=RESET"] = {**nl_memory, "memory_terminal_CR": "RESET"}
    out["LSHADE,memory_no_success=RESET"] = {**nl_memory, "memory_no_success": "RESET"}
    out["LSHADE,memory_F_record=LAST"] = {**nl_memory, "memory_F_record": "LAST"}
    return out


CASES = {**{f"preset:{name}": R.PRESETS[name].settings(DIM) for name in R.PRESETS}, **_single_options()}


def run_case(settings: dict, fid: int) -> float:
    problem = ioh.get_problem(fid, 1, DIM)
    kwargs = dict(settings)
    kwargs.setdefault("lambda0", 20)
    if kwargs.get("lambda0", 20) > 20:
        kwargs["lambda0"] = 20  # keep generations comparable within the small budget
    opt = modde.ModularDE(problem, budget=BUDGET, seed=SEED, **kwargs)
    opt.run()
    return float(opt.best_f)


def platform_key() -> str:
    compiler = _core.build_info()["compiler"].split()[0].lower()
    return f"{sys.platform}-{compiler}"
