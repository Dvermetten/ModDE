"""Short descriptions of the modules and settings, for tools that show them to users.

Each text is plain ASCII, at most 240 characters (two or three lines), and says what the
module or setting does, not how it is implemented: the full rules are in the registry's
``doc`` and on the module pages of the documentation. Read them through
:func:`modde.module_info` and :func:`modde.setting_info`; the configuration space carries
them too (``hp.meta["info"]``, ``cs.meta["modde_modules"]``).
"""
from __future__ import annotations

#: One text per module (setting category of the registry).
MODULE_INFO: dict[str, str] = {
    "settings": "The problem and the run: dimension, bounds, budget, target and seed. These are "
                "not tuned; they come from the problem or from the user.",
    "population_size": "How many individuals the population has and how that changes during the "
                       "run: a constant size, a size that shrinks over the budget, and restarts "
                       "when the population has converged.",
    "initialization": "How the first population is created: the sampler that spreads the points "
                      "over the search space, and optional extra candidates (opposite points or "
                      "oversampling) of which the best are kept.",
    "mutation": "How a donor vector is built from other individuals: a base vector plus scaled "
                "differences between population members. This sets the balance between "
                "exploring widely and converging towards the best points.",
    "archive": "An optional store of solutions that recently left the population. Difference "
               "vectors may draw from it, which keeps more diversity in the search directions "
               "at no extra evaluations.",
    "crossover": "How the trial vector mixes coordinates of the donor and of the current "
                 "individual. The crossover rate CR sets how many coordinates come from the "
                 "donor.",
    "bound_correction": "What happens to coordinates of a trial vector that fall outside the "
                        "search space: clipping, reflection, resampling and similar repairs.",
    "adaptation": "How the scale factor F and the crossover rate CR are chosen: kept constant, "
                  "self-adapted per individual, or learned from the values that produced "
                  "successful trials.",
    "oppositional_generation": "Opposition-based generation jumping: now and then, add the "
                               "opposite points of the population within its current range and "
                               "keep the best individuals.",
    "ensemble": "Run several mutation and crossover configurations side by side. Each generation "
                "the individuals are divided over them, with shares that can follow how well "
                "each configuration does.",
}

#: One text per setting.
SETTING_INFO: dict[str, str] = {
    # ---- problem and run
    "dim": "Number of variables of the problem. Taken from the problem when it is an ioh problem.",
    "budget": "Maximum number of function evaluations of the run (default 10000 times the "
              "dimension).",
    "lb": "Lower bounds of the search space, one per variable or one for all.",
    "ub": "Upper bounds of the search space, one per variable or one for all.",
    "target": "Stop as soon as this objective value is reached.",
    "max_generations": "Optional limit on the number of generations, next to the budget.",
    "seed": "Seed of the random number generator; the same seed and settings give the same run.",
    "track_evaluations": "Record statistics after every single evaluation instead of every "
                         "generation. Evaluates one point at a time, which is slower.",
    "initial_population": "Start from these points instead of sampling the first population.",
    "initial_fitness": "Known objective values of the initial population, so they are not "
                       "evaluated again.",
    # ---- population size
    "lambda0": "Initial population size. Larger populations explore more but converge more "
               "slowly; the default is 10 times the dimension.",
    "population_reduction": "Shrink the population during the run, from the initial size to a "
                            "minimum at the end of the budget: linearly (L-SHADE) or faster "
                            "early on (NONLINEAR).",
    "lambda_min": "Population size at the end of the budget when the population shrinks.",
    "restarts": "Start again from a fresh population when the current one has converged or "
                "stopped improving, using the remaining budget (j2020).",
    "restart_tol": "Restart rule: individuals whose objective value is this close to the best "
                   "count as equal to it.",
    "restart_equal_fraction": "Restart when more than this fraction of the population is equal "
                              "to the best individual (1 switches this rule off).",
    "restart_stagnation": "Restart when the best individual has not improved for this fraction "
                          "of the budget (1 switches this rule off).",
    "restart_keep_best": "At a restart, put the best point found so far into the new population.",
    # ---- initialisation
    "base_sampler": "How the first population is spread over the search space: uniformly at "
                    "random, Gaussian, or with a more even design (Sobol, Halton, Latin "
                    "hypercube).",
    "oppositional_initialization": "Also evaluate the opposite (or quasi-opposite) point of each "
                                   "initial point and keep the best (opposition-based DE).",
    "oppositional_initialization_factor": "How far the opposite points lie from the centre of "
                                          "the search space: 1 is the full opposite, 0 the centre.",
    "oversampling_factor": "Sample this many extra initial candidates (as a fraction of the "
                           "population size) and keep the best.",
    # ---- mutation
    "mutation_base": "The vector the mutation starts from: a random individual (RAND), the best "
                     "one (BEST, greedy) or the individual itself (TARGET).",
    "mutation_reference": "Optionally add a step from the individual towards another one: a "
                          "random, the best, or one of the best p percent (PBEST, as in JADE and "
                          "SHADE).",
    "mutation_n_comps": "Number of scaled difference vectors added to the base vector; more "
                        "differences give larger, more varied steps.",
    "pbest_sampling": "How the fraction p of best individuals for the PBEST step is set: random "
                      "per individual, fixed, changing linearly over the run, or following the "
                      "success rate.",
    "pbest_rate": "Fraction p of the population from which the PBEST individual is drawn (start "
                  "value when p changes linearly).",
    "pbest_rate_end": "Value of p at the end of the budget when p changes linearly.",
    "pbest_sr_rate": "Value of p when no trial succeeded in the last generation, for p that "
                     "follows the success rate (L-SRTDE).",
    "pbest_sr_decay": "How quickly p drops as the success rate rises, for p that follows the "
                      "success rate (L-SRTDE).",
    "pbest_exclude_target": "Never use the individual itself as its PBEST individual, during "
                            "the first part of the run (iL-SHADE, jSO).",
    "pbest_exclude_until": "Fraction of the budget during which the PBEST individual must differ "
                           "from the individual itself.",
    "pbest_rate_max": "Largest p when p is drawn at random per individual (SHADE).",
    "donor_selection": "How the individuals in the difference vectors are chosen: uniformly, or "
                       "with a preference for better ones by fitness rank (LSHADE-RSP, L-SRTDE).",
    "donor_selection_roles": "Which of the two individuals in a difference vector is chosen by "
                             "rank: the first, the second, or both.",
    "donor_selection_pressure": "How strongly rank-based selection prefers the best individuals; "
                                "higher values focus on fewer of them.",
    "mutation_use_weighted_F": "Use a smaller F for the step towards the reference early in the "
                               "run and a larger one late (jSO).",
    "mutation_reference_scale": "Scale of the step towards the reference: F, or a random factor "
                                "per individual or per coordinate (CoDE, MPEDE, EPSDE).",
    "mutation_ordered_donors": "Order the individuals of the first difference by fitness, so "
                               "the step points from worse towards better regions (EBSHADE).",
    # ---- archive
    "use_archive": "Keep an archive of solutions that left the population and let difference "
                   "vectors draw from it, for more diverse steps (JADE).",
    "archive_content": "What enters the archive: the parents replaced by better trials (as in "
                       "the papers) or the successful trials (as in the L-SHADE code).",
    "archive_selection": "How often a difference vector uses the archive: in proportion to its "
                         "size, or adapted to how useful archive members were (NL-SHADE-RSP).",
    "archive_rate": "Archive size relative to the population size.",
    # ---- crossover
    "crossover": "How the trial mixes donor and individual: per coordinate (BIN), in one block "
                 "(EXP), a random choice of the two per generation, or no crossover (NONE).",
    "crossover_exp_prob": "Probability that a generation uses exponential instead of binomial "
                          "crossover.",
    "crossover_bin_CR": "Crossover rate of the binomial generations: the adapted CR, or a ramp "
                        "from 0 up over the second half of the run (NL-SHADE-RSP).",
    "crossover_exp_wrap": "Whether the block of exponential crossover may wrap around from the "
                          "last coordinate to the first.",
    "eigen_crossover": "Cross over in a rotated coordinate system aligned with the population's "
                       "shape, which helps on problems with correlated variables.",
    "eigen_crossover_prob": "Probability that a generation crosses over in the rotated "
                            "coordinate system instead of the original one.",
    "eigen_crossover_subset": "Which individuals determine the rotation: the whole population, "
                              "the best ones, or those closest to the best.",
    "eigen_crossover_subset_size": "Size of that group of individuals, as a fraction of the "
                                   "population.",
    # ---- bound correction
    "bound_correction": "How coordinates outside the bounds are repaired: clipped to the bound, "
                        "reflected, resampled, moved between bound and parent, or left as they "
                        "are.",
    "hvb_alpha": "For the HVB repair: how close the repaired coordinate lies to the violated "
                 "bound instead of to the parent.",
    # ---- F and CR
    "F0": "Initial scale factor F: the size of the mutation steps. Also the starting value when "
          "F is adapted.",
    "CR0": "Initial crossover rate CR: the share of coordinates taken from the donor. Also the "
           "starting value when CR is adapted.",
    "adaptation_method_F": "How F is controlled: constant, learned from successful values "
                           "(SHADE), self-adapted per individual (jDE), or set by the success "
                           "rate (L-SRTDE).",
    "adaptation_method_CR": "How CR is controlled: constant, learned from successful values "
                            "(SHADE, L-SHADE), or self-adapted per individual (jDE).",
    "memory_size": "Number of entries in the memory of successful F and CR values; more entries "
                   "adapt more slowly but more robustly.",
    "shade_scale_F": "Spread of the new F values around the remembered value.",
    "shade_scale_CR": "Spread of the new CR values around the remembered value.",
    "shade_F_redraw": "How a non-positive F is redrawn: from another memory entry or from the "
                      "same one.",
    "memory_weights": "How successful values are weighted when the memory is updated: by "
                      "improvement (SHADE), by step length (DISH), or equally (JADE).",
    "memory_learning_rate": "How fast the memory follows new successful values: 1 replaces the "
                            "old value, smaller values average with it.",
    "memory_fixed_slot": "Keep one memory entry fixed at F = CR = 0.9, which keeps large steps "
                         "possible (iL-SHADE, jSO, LSHADE-RSP).",
    "memory_CR_record": "Which CR a successful trial reports to the memory: the sampled value or "
                        "the share of coordinates actually taken from the donor.",
    "memory_terminal_CR": "How L-SHADE's terminal CR value is handled once a memory entry "
                          "reaches it.",
    "memory_no_success": "What the memory does in a generation without successful trials: keep "
                         "its values or reset an entry to 0.5.",
    "memory_F_record": "Which F a successful trial reports to the memory: its own sampled value "
                       "or the last one drawn in the generation.",
    "CR_sorting": "Give the smallest crossover rates of a generation to the best individuals, "
                  "so good solutions change less (NL-SHADE-RSP).",
    "jde_tau_F": "jDE: probability that an individual draws a new F.",
    "jde_F_lower": "jDE: smallest value of a new F.",
    "jde_F_width": "jDE: width of the range of new F values.",
    "jde_tau_CR": "jDE: probability that an individual draws a new CR.",
    "parameter_caps": "Limit F from above and CR from below early in the run, as jSO or iL-SHADE "
                      "do, to avoid premature convergence.",
    # ---- oppositional generation
    "oppositional_generation": "Opposition-based generation jumping: now and then, add the "
                               "opposite points of the population and keep the best individuals.",
    "oppositional_jump_rate": "Probability that a generation performs an opposition jump.",
    # ---- ensemble
    "ensemble": "A list of mutation and crossover configurations that run side by side; each "
                "individual uses one of them per generation.",
    "ensemble_assignment": "How the individuals are divided over the configurations each "
                           "generation: drawn one by one, by stochastic universal sampling, or "
                           "in groups.",
    "ensemble_credit": "How the shares of the configurations follow their results: success "
                       "rate, improvement, a reward for the best one, or fixed equal shares.",
    "ensemble_shared_FCR": "Whether the configurations share one F and CR control or each learn "
                           "their own.",
    "ensemble_window": "Number of generations over which the results of the configurations are "
                       "counted.",
    "ensemble_floor": "Smallest share a configuration keeps, so none disappears completely.",
}
