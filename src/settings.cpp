// Settings resolution: dev/spec/settings.md §1.

#include <algorithm>
#include <set>
#include <random>
#include <sstream>
#include <stdexcept>

#include "modde/sampling.hpp"
#include "modde/settings.hpp"

namespace modde
{
    namespace
    {
        [[noreturn]] void fail(const std::string &msg) { throw std::invalid_argument(msg); }

        template <typename T>
        void check_range(const std::optional<T> &v, const char *name, T lo, std::optional<T> hi = std::nullopt)
        {
            if (!v)
                return;
            if (*v < lo || (hi && *v > *hi))
            {
                std::ostringstream oss;
                oss << name << " = " << *v << " is outside its valid range [" << lo << ", "
                    << (hi ? std::to_string(*hi) : std::string("inf")) << "]";
                fail(oss.str());
            }
        }

        // ---- ensemble arms (spec/ensemble.md) ---------------------------------------
        // Settings an arm may change: its operators. With ensemble_shared_FCR the F/CR
        // control is the run's, so only mutation and crossover.
#define MODDE_ARM_MUTATION_VALUES(X) X(pbest_rate) X(pbest_rate_max) X(pbest_rate_end) X(pbest_rate_sr) \
    X(pbest_rate_decay) X(pbest_exclude_until) X(rank_pressure) X(crossover_exp_prob) X(eigen_crossover_prob) X(eigen_crossover_subset_size)
#define MODDE_ARM_FCR_VALUES(X) X(F0) X(CR0) X(memory_size) X(shade_scale_F) X(shade_scale_CR) \
    X(memory_learning_rate) X(jde_tau_F) X(jde_F_lower) X(jde_F_width) X(jde_tau_CR)
#define MODDE_ARM_MUTATION_MODULES(X) X(mutation_base) X(mutation_reference) X(mutation_n_comps) X(pbest_sampling) \
    X(pbest_exclude_target) X(donor_selection) X(donor_selection_roles) X(mutation_use_weighted_F) \
    X(mutation_reference_scale) X(mutation_ordered_donors) X(use_archive) X(archive_selection) \
    X(crossover) X(crossover_bin_CR) X(crossover_exp_wrap) X(eigenvalue_crossover) X(eigen_crossover_subset)
#define MODDE_ARM_FCR_MODULES(X) X(adaptation_method_F) X(adaptation_method_CR) X(shade_F_redraw) X(memory_weights) \
    X(memory_fixed_slot) X(memory_CR_record) X(memory_terminal_CR) X(memory_no_success) X(memory_F_record) \
    X(CR_sorting) X(use_jso_caps) X(use_ilshade_caps)
#define MODDE_RUN_MODULES(X) X(base_sampler) X(oppositional_initialization) X(archive_content) X(bound_correction) \
    X(population_reduction) X(restarts) X(restart_keep_best) X(oppositional_generation) X(ensemble_shared_FCR) \
    X(ensemble_assignment) X(ensemble_credit)
#define MODDE_RUN_VALUES(X) X(budget) X(lb) X(ub) X(target) X(max_generations) X(seed) X(initial_population) \
    X(initial_fitness) X(oppositional_initialization_factor) X(oversampling_factor) X(lambda0) X(lambda_min) \
    X(restart_tol) X(restart_equal_fraction) X(restart_stagnation) X(archive_rate) X(hvb_alpha) X(oppositional_jump_rate) \
    X(ensemble_window) X(ensemble_floor)

        //! Names of the operator values and modules an arm sets itself (its optionals that are set,
        //! its modules that differ from the run's). Errors for settings of the whole run.
        std::set<std::string> arm_own_names(const Settings &arm, const Settings &run, std::size_t k)
        {
            const std::string where = "ensemble arm " + std::to_string(k) + ": ";
            std::set<std::string> own;
#define MODDE_RUN_ONLY(name)                                                                                       \
    if (arm.name)                                                                                                  \
        fail(where + #name " is a setting of the whole run, not of an arm");
            MODDE_RUN_VALUES(MODDE_RUN_ONLY)
#undef MODDE_RUN_ONLY
            if (arm.dim != run.dim)
                fail(where + "dim differs from the run's");
            if (!arm.arms.empty())
                fail(where + "an arm cannot have arms");
#define MODDE_OWN_VALUE(name)                                                                                      \
    if (arm.name)                                                                                                  \
        own.insert(#name);
            MODDE_ARM_MUTATION_VALUES(MODDE_OWN_VALUE)
            MODDE_ARM_FCR_VALUES(MODDE_OWN_VALUE)
#undef MODDE_OWN_VALUE
#define MODDE_OWN_MODULE(name)                                                                                     \
    if (arm.modules.name != run.modules.name)                                                                      \
        own.insert(#name);
            MODDE_ARM_MUTATION_MODULES(MODDE_OWN_MODULE)
            MODDE_ARM_FCR_MODULES(MODDE_OWN_MODULE)
#undef MODDE_OWN_MODULE
#define MODDE_RUN_MODULE(name)                                                                                     \
    if (arm.modules.name != run.modules.name)                                                                      \
        fail(where + #name " is a setting of the whole run, not of an arm");
            MODDE_RUN_MODULES(MODDE_RUN_MODULE)
#undef MODDE_RUN_MODULE
            if (run.modules.ensemble_shared_FCR)
            {
#define MODDE_NOT_SHARED(name)                                                                                     \
    if (own.count(#name))                                                                                          \
        fail(where + #name " is shared by the arms (ensemble_shared_FCR = True); set it for the whole run");
                MODDE_ARM_FCR_VALUES(MODDE_NOT_SHARED)
                MODDE_ARM_FCR_MODULES(MODDE_NOT_SHARED)
#undef MODDE_NOT_SHARED
            }
            return own;
        }

        //! The unresolved settings of an arm: the run's user settings with the arm's operators.
        Settings arm_settings(const Settings &arm, const Settings &user, const Settings &resolved)
        {
            Settings a = user;
            a.arms.clear();
            a.seed = resolved.seed;             // one random stream
            a.lambda_min = resolved.lambda_min; // derived from every arm's needs
            a.ensemble_window = resolved.ensemble_window; // defaults of the run's credit rule
            a.ensemble_floor = resolved.ensemble_floor;
#define MODDE_TAKE_VALUE(name)                                                                                     \
    if (arm.name)                                                                                                  \
        a.name = arm.name;
            MODDE_ARM_MUTATION_VALUES(MODDE_TAKE_VALUE)
            if (!user.modules.ensemble_shared_FCR)
            {
                MODDE_ARM_FCR_VALUES(MODDE_TAKE_VALUE)
            }
#undef MODDE_TAKE_VALUE
#define MODDE_TAKE_MODULE(name) a.modules.name = arm.modules.name;
            MODDE_ARM_MUTATION_MODULES(MODDE_TAKE_MODULE)
            if (!user.modules.ensemble_shared_FCR)
            {
                MODDE_ARM_FCR_MODULES(MODDE_TAKE_MODULE)
            }
#undef MODDE_TAKE_MODULE
            return a;
        }

        //! "X has no effect with the current modules" -> X (empty for other warnings).
        std::string inactive_name(const std::string &w)
        {
            const std::string tail = " has no effect with the current modules";
            if (w.size() > tail.size() && w.compare(w.size() - tail.size(), tail.size(), tail) == 0)
                return w.substr(0, w.size() - tail.size());
            return {};
        }

        bool contains(const std::vector<std::string> &v, const std::string &w)
        {
            return std::find(v.begin(), v.end(), w) != v.end();
        }
    } // namespace

    std::size_t Settings::n_parents_needed() const
    {
        std::size_t n = 2 * modules.mutation_n_comps;
        n += modules.mutation_base == MutationBase::RAND;
        n += modules.mutation_reference == MutationReference::RAND;
        return n;
    }

    Settings Settings::resolve() const
    {
        Settings s = *this;
        s.warnings.clear();
        s.provenance.clear();
        const auto d = dim;
        if (d < 1)
            fail("dim must be >= 1");

        // Record provenance of a field: USER (or PROBLEM) if set, else fill.
        auto mark = [&](const char *name, bool was_set, Provenance fallback)
        {
            if (was_set)
                s.provenance[name] = problem_fields.count(name) ? Provenance::PROBLEM : Provenance::USER;
            else
                s.provenance[name] = fallback;
        };
        auto def = [&](auto &field, const char *name, auto value)
        {
            const bool was_set = field.has_value();
            if (!was_set)
                field = value;
            mark(name, was_set, Provenance::DEFAULT);
        };

        // ---- bounds (D-B2: required, no silent [-5, 5]) ----------------------
        if (!s.lb || !s.ub)
            fail("lb and ub are required (they are taken from the problem for ioh problems)");
        if (static_cast<std::size_t>(s.lb->size()) != d || static_cast<std::size_t>(s.ub->size()) != d)
            fail("lb and ub must have length dim");
        if (!s.lb->allFinite() || !s.ub->allFinite())
            fail("lb and ub must be finite");
        if (!((s.ub->array() - s.lb->array()) > 0).all())
            fail("lb must be strictly smaller than ub in every dimension");
        mark("lb", true, Provenance::USER);
        mark("ub", true, Provenance::USER);

        // ---- defaults ----------------------------------------------------------
        def(s.budget, "budget", static_cast<std::size_t>(10000 * d));
        def(s.lambda0, "lambda0", static_cast<std::size_t>(10 * d));
        def(s.oppositional_initialization_factor, "oppositional_initialization_factor", Float{1.0});
        def(s.oversampling_factor, "oversampling_factor", Float{0.0});
        def(s.pbest_rate, "pbest_rate", Float{0.11});
        def(s.pbest_rate_max, "pbest_rate_max", Float{0.2});
        def(s.pbest_rate_sr, "pbest_rate_sr", Float{0.7});
        def(s.pbest_rate_decay, "pbest_rate_decay", Float{7.0});
        def(s.pbest_exclude_until, "pbest_exclude_until", Float{0.5});
        def(s.rank_pressure, "rank_pressure", Float{3.0});
        def(s.archive_rate, "archive_rate", Float{1.0});
        def(s.crossover_exp_prob, "crossover_exp_prob", Float{0.5});
        def(s.eigen_crossover_prob, "eigen_crossover_prob", Float{1.0});
        def(s.eigen_crossover_subset_size, "eigen_crossover_subset_size", Float{0.5});
        def(s.hvb_alpha, "hvb_alpha", Float{0.5});
        def(s.F0, "F0", Float{0.5});
        def(s.CR0, "CR0", Float{0.9});
        def(s.memory_size, "memory_size", std::size_t{6});
        def(s.shade_scale_F, "shade_scale_F", Float{0.1});
        def(s.shade_scale_CR, "shade_scale_CR", Float{0.1});
        def(s.memory_learning_rate, "memory_learning_rate", Float{1.0});
        def(s.jde_tau_F, "jde_tau_F", Float{0.1});
        def(s.jde_F_lower, "jde_F_lower", Float{0.1});
        def(s.jde_F_width, "jde_F_width", Float{0.9});
        def(s.jde_tau_CR, "jde_tau_CR", Float{0.1});
        def(s.oppositional_jump_rate, "oppositional_jump_rate", Float{0.3});
        if (!arms.empty())
        {
            // per credit rule: SaDE learning period 50 and ε 0.01; IMODE one generation and
            // [0.1, 0.9]; MPEDE period 20 and indicator share 0.2 (their code)
            const auto credit = s.modules.ensemble_credit;
            def(s.ensemble_window, "ensemble_window",
                std::size_t{credit == EnsembleCredit::SUCCESS_RATE ? 50u : credit == EnsembleCredit::REWARD ? 20u : 1u});
            def(s.ensemble_floor, "ensemble_floor",
                Float{credit == EnsembleCredit::SUCCESS_RATE ? 0.01 : credit == EnsembleCredit::REWARD ? 0.2 : 0.1});
        }
        else
        {
            def(s.ensemble_window, "ensemble_window", std::size_t{1});
            def(s.ensemble_floor, "ensemble_floor", Float{0.1});
        }
        def(s.restart_tol, "restart_tol", Float{1e-12});
        def(s.restart_equal_fraction, "restart_equal_fraction", Float{0.25});
        def(s.restart_stagnation, "restart_stagnation", Float{0.1});
        if (s.target)
            mark("target", true, Provenance::USER);
        if (s.max_generations)
            mark("max_generations", true, Provenance::USER);
        {
            const bool was_set = s.seed.has_value();
            if (!was_set)
                s.seed = (static_cast<std::uint64_t>(std::random_device{}()) << 32) ^ std::random_device{}();
            mark("seed", was_set, Provenance::DEFAULT);
        }

        // ---- derived -------------------------------------------------------------
        std::size_t needed = s.n_parents_needed();
        if (!arms.empty()) // the arms' operators replace the run's
        {
            needed = 0;
            for (const auto &a : arms)
                needed = std::max(needed, a.n_parents_needed());
        }
        {
            const bool was_set = s.lambda_min.has_value();
            if (!was_set)
                // never above lambda0: a derived value must not cause an error (spec/population_size.md)
                s.lambda_min = std::min<std::size_t>(*s.lambda0, std::max<std::size_t>(4, needed + 1));
            mark("lambda_min", was_set, Provenance::DERIVED);
        }
        {
            const bool was_set = s.pbest_rate_end.has_value();
            if (!was_set)
                s.pbest_rate_end = *s.pbest_rate / 2; // jSO / iL-SHADE: p_max * (1 - 0.5 t)
            mark("pbest_rate_end", was_set, Provenance::DERIVED);
        }

        // ---- ranges --------------------------------------------------------------
        const auto &m = s.modules;
        check_range<std::size_t>(s.budget, "budget", 1);
        check_range<std::size_t>(s.lambda0, "lambda0", 1);
        check_range<std::size_t>(s.lambda_min, "lambda_min", 1);
        check_range<std::size_t>(s.memory_size, "memory_size", 1);
        check_range<std::size_t>(s.max_generations, "max_generations", 1);
        check_range<Float>(s.oppositional_initialization_factor, "oppositional_initialization_factor", 0, 1.0);
        check_range<Float>(s.oversampling_factor, "oversampling_factor", 0);
        check_range<Float>(s.pbest_rate, "pbest_rate", 0, 1.0);
        check_range<Float>(s.pbest_rate_max, "pbest_rate_max", 0, 1.0);
        check_range<Float>(s.pbest_rate_end, "pbest_rate_end", 0, 1.0);
        check_range<Float>(s.pbest_rate_sr, "pbest_rate_sr", 0, 1.0);
        check_range<Float>(s.pbest_rate_decay, "pbest_rate_decay", 0);
        check_range<Float>(s.pbest_exclude_until, "pbest_exclude_until", 0, 1.0);
        check_range<Float>(s.rank_pressure, "rank_pressure", 0);
        check_range<Float>(s.memory_learning_rate, "memory_learning_rate", 0, 1.0);
        check_range<Float>(s.archive_rate, "archive_rate", 0);
        check_range<Float>(s.crossover_exp_prob, "crossover_exp_prob", 0, 1.0);
        check_range<Float>(s.eigen_crossover_prob, "eigen_crossover_prob", 0, 1.0);
        check_range<Float>(s.eigen_crossover_subset_size, "eigen_crossover_subset_size", 0, 1.0);
        check_range<Float>(s.hvb_alpha, "hvb_alpha", 0, 1.0);
        check_range<Float>(s.F0, "F0", 0);
        check_range<Float>(s.CR0, "CR0", 0, 1.0);
        check_range<Float>(s.shade_scale_F, "shade_scale_F", 0);
        check_range<Float>(s.shade_scale_CR, "shade_scale_CR", 0);
        check_range<Float>(s.jde_tau_F, "jde_tau_F", 0, 1.0);
        check_range<Float>(s.jde_F_lower, "jde_F_lower", 0);
        check_range<Float>(s.jde_F_width, "jde_F_width", 0);
        check_range<Float>(s.jde_tau_CR, "jde_tau_CR", 0, 1.0);
        check_range<Float>(s.oppositional_jump_rate, "oppositional_jump_rate", 0, 1.0);
        check_range<Float>(s.restart_tol, "restart_tol", 0);
        check_range<std::size_t>(s.ensemble_window, "ensemble_window", 1);
        check_range<Float>(s.ensemble_floor, "ensemble_floor", 0, 1.0);
        check_range<Float>(s.restart_equal_fraction, "restart_equal_fraction", 0, 1.0);
        check_range<Float>(s.restart_stagnation, "restart_stagnation", 0);

        // ---- consistency (errors) -----------------------------------------------
        if (*s.lambda0 < needed + 1)
            fail("lambda0 = " + std::to_string(*s.lambda0) + " is too small: the mutation needs " +
                 std::to_string(needed) + " distinct parents besides the target (lambda0 >= " +
                 std::to_string(needed + 1) + ")");
        if (m.population_reduction != PopulationReduction::NONE)
        {
            if (*s.lambda_min < needed + 1)
                fail("lambda_min = " + std::to_string(*s.lambda_min) + " is too small for the mutation (needs >= " +
                     std::to_string(needed + 1) + ")");
            if (*s.lambda_min > *s.lambda0)
                fail("lambda_min = " + std::to_string(*s.lambda_min) + " is larger than lambda0 = " +
                     std::to_string(*s.lambda0));
        }
        if (m.shade_F() && (*s.F0 <= 0 || *s.shade_scale_F <= 0))
            fail("SHADE F adaptation requires F0 > 0 and shade_scale_F > 0");
        if (*s.memory_learning_rate <= 0)
            fail("memory_learning_rate must be > 0 (1 replaces the memory value, smaller values smooth it)");
        if (m.use_jso_caps && m.use_ilshade_caps)
            fail("use_jso_caps and use_ilshade_caps cannot both be on");
        if (m.base_sampler == BaseSampler::SOBOL && d > static_cast<std::size_t>(sobol::max_dim))
            fail("SOBOL supports at most " + std::to_string(sobol::max_dim) + " dimensions");

        std::size_t init_evals = *s.lambda0;
        if (s.initial_population)
        {
            const auto &P = *s.initial_population;
            if (static_cast<std::size_t>(P.cols()) != d)
                fail("initial_population must have dim columns (n x d)");
            if (static_cast<std::size_t>(P.rows()) < *s.lambda0)
                fail("initial_population has fewer rows than lambda0");
            for (Index i = 0; i < P.rows(); ++i)
                if (((P.row(i).transpose().array() < s.lb->array()) || (P.row(i).transpose().array() > s.ub->array())).any())
                    fail("initial_population contains points outside the bounds");
            if (s.initial_fitness && s.initial_fitness->size() != P.rows())
                fail("initial_fitness must have one value per row of initial_population");
            init_evals = s.initial_fitness ? 0 : static_cast<std::size_t>(P.rows());
            mark("initial_population", true, Provenance::USER);
        }
        else if (s.initial_fitness)
            fail("initial_fitness requires initial_population");
        if (*s.budget < init_evals)
            fail("budget = " + std::to_string(*s.budget) + " is smaller than the initial population evaluations (" +
                 std::to_string(init_evals) + ")");

        // ---- warnings: user values that have no effect (step 5) ------------------
        auto inactive = [&](const char *name, bool user_set, bool active)
        {
            if (user_set && !active)
                s.warnings.push_back(std::string(name) + " has no effect with the current modules");
        };
        const bool pbest = m.mutation_reference == MutationReference::PBEST;
        inactive("pbest_rate", pbest_rate.has_value(),
                 pbest && (m.pbest_sampling == PbestSampling::FIXED || m.pbest_sampling == PbestSampling::LINEAR));
        inactive("pbest_rate_sr", pbest_rate_sr.has_value(), pbest && m.pbest_sampling == PbestSampling::SUCCESS_RATE);
        inactive("pbest_rate_end", pbest_rate_end.has_value(), pbest && m.pbest_sampling == PbestSampling::LINEAR);
        inactive("pbest_rate_decay", pbest_rate_decay.has_value(),
                 pbest && m.pbest_sampling == PbestSampling::SUCCESS_RATE);
        const bool ranked_terms = m.donor_selection != DonorSelection::UNIFORM && m.mutation_n_comps > 0;
        inactive("rank_pressure", rank_pressure.has_value(),
                 ranked_terms && m.donor_selection == DonorSelection::EXP_RANK);
        inactive("pbest_rate_max", pbest_rate_max.has_value(), pbest && m.pbest_sampling == PbestSampling::RANDOM);
        inactive("pbest_exclude_until", pbest_exclude_until.has_value(), pbest && m.pbest_exclude_target);
        inactive("archive_rate", archive_rate.has_value(), m.use_archive);
        inactive("crossover_exp_prob", crossover_exp_prob.has_value(), m.crossover == CrossoverType::BIN_EXP);
        inactive("eigen_crossover_prob", eigen_crossover_prob.has_value(),
                 m.eigenvalue_crossover && m.crossover != CrossoverType::NONE);
        inactive("eigen_crossover_subset_size", eigen_crossover_subset_size.has_value(),
                 m.eigenvalue_crossover && m.eigen_crossover_subset != EigenSubset::ALL);
        inactive("hvb_alpha", hvb_alpha.has_value(), m.bound_correction == BoundCorrectionType::HVB);
        inactive("oppositional_initialization_factor", oppositional_initialization_factor.has_value(),
                 m.oppositional_initialization != OppositionalInitialization::NONE);
        inactive("memory_size", memory_size.has_value(), m.shade_F() || m.shade_CR());
        inactive("shade_scale_F", shade_scale_F.has_value(), m.shade_F());
        inactive("shade_scale_CR", shade_scale_CR.has_value(), m.shade_CR());
        inactive("memory_learning_rate", memory_learning_rate.has_value(), m.shade_F() || m.shade_CR());
        inactive("jde_tau_F", jde_tau_F.has_value(), m.adaptation_method_F == AdaptationF::JDE);
        inactive("jde_F_lower", jde_F_lower.has_value(), m.adaptation_method_F == AdaptationF::JDE);
        inactive("jde_F_width", jde_F_width.has_value(), m.adaptation_method_F == AdaptationF::JDE);
        inactive("jde_tau_CR", jde_tau_CR.has_value(), m.adaptation_method_CR == AdaptationCR::JDE);
        inactive("oppositional_jump_rate", oppositional_jump_rate.has_value(), m.oppositional_generation);
        inactive("lambda_min", lambda_min.has_value(), m.population_reduction != PopulationReduction::NONE);
        inactive("restart_tol", restart_tol.has_value(), m.restarts);
        inactive("restart_equal_fraction", restart_equal_fraction.has_value(), m.restarts);
        inactive("restart_stagnation", restart_stagnation.has_value(), m.restarts);
        inactive("ensemble_window", ensemble_window.has_value(),
                 !arms.empty() && m.ensemble_credit != EnsembleCredit::NONE);
        inactive("ensemble_floor", ensemble_floor.has_value(),
                 !arms.empty() && m.ensemble_credit != EnsembleCredit::NONE);
        if (m.use_archive && m.mutation_n_comps == 0)
            s.warnings.push_back("use_archive has no effect when mutation_n_comps = 0");
        if (m.mutation_n_comps == 0 && m.mutation_reference == MutationReference::NONE)
            s.warnings.push_back(
                m.mutation_base == MutationBase::BEST
                    ? "mutation_n_comps = 0 with mutation_base = BEST and no mutation_reference: every donor is "
                      "the best individual, so the population collapses (interaction study: conflict)"
                : m.mutation_base == MutationBase::TARGET
                    ? "mutation_n_comps = 0 with mutation_base = TARGET and no mutation_reference: every donor "
                      "equals its target, so the population never changes"
                    : "mutation_n_comps = 0 without a mutation_reference: donors are random population members "
                      "without a difference vector, and the search only recombines existing points "
                      "(interaction study: worse than classic DE)");
        if (m.memory_fixed_slot == MemoryFixedSlot::LAST && (m.shade_F() || m.shade_CR()) && *s.memory_size < 2)
            s.warnings.push_back("memory_fixed_slot = LAST with memory_size = 1: the only slot is fixed at 0.9, so "
                                 "the memory does not adapt F and CR");
        if (m.donor_selection != DonorSelection::UNIFORM && m.mutation_n_comps == 0)
            s.warnings.push_back("donor_selection has no effect when mutation_n_comps = 0");
        if (m.use_archive && *s.archive_rate == 0)
            s.warnings.push_back("archive_rate = 0: the archive has capacity 0 and stays empty");
        if (m.mutation_use_weighted_F && m.mutation_reference == MutationReference::NONE)
            s.warnings.push_back("mutation_use_weighted_F has no effect when mutation_reference = NONE");
        if (m.mutation_use_weighted_F && m.mutation_reference != MutationReference::NONE &&
            m.mutation_reference_scale != ReferenceScale::F)
            s.warnings.push_back("mutation_use_weighted_F has no effect when mutation_reference_scale is not F");
        // (options outside their active_when conditions are reported by the Python layer)
        const bool ordered = m.mutation_ordered_donors && m.mutation_reference != MutationReference::NONE &&
                             m.mutation_n_comps > 0;
        if (m.mutation_ordered_donors && m.mutation_reference != MutationReference::NONE && m.mutation_n_comps == 0)
            s.warnings.push_back("mutation_ordered_donors has no effect when mutation_n_comps = 0");
        if (ordered && m.use_archive)
            s.warnings.push_back("mutation_ordered_donors draws its three members from the population: the "
                                 "mutation does not use the archive");
        if (m.crossover == CrossoverType::NONE && m.eigenvalue_crossover)
            s.warnings.push_back("eigenvalue_crossover has no effect with crossover = NONE");
        if (m.crossover == CrossoverType::NONE && m.adaptation_method_CR != AdaptationCR::NONE)
            s.warnings.push_back("crossover = NONE does not use CR: the CR control has no effect on the trials");
        if (s.initial_population &&
            (m.base_sampler != BaseSampler::UNIFORM ||
             m.oppositional_initialization != OppositionalInitialization::NONE || oversampling_factor.has_value()))
            s.warnings.push_back("sampling modules have no effect when initial_population is given");

        if (!arms.empty())
        {
            if (arms.size() < 2)
                fail("an ensemble needs at least 2 arms");
            if (m.ensemble_credit == EnsembleCredit::IMPROVEMENT && *s.ensemble_floor > 0.5)
                fail("ensemble_floor must be at most 0.5 with ensemble_credit = IMPROVEMENT "
                     "(probabilities are clipped to [floor, 1 - floor])");
            if (m.ensemble_credit == EnsembleCredit::REWARD &&
                *s.ensemble_floor * static_cast<Float>(arms.size()) > 1.0)
                fail("ensemble_floor * number of arms must be at most 1 with ensemble_credit = REWARD "
                     "(every arm keeps a share ensemble_floor)");
            // A warning of the run is kept only if every arm has it too (an arm's own settings can
            // make a run value active). An arm reports the warnings about values it sets itself,
            // and other warnings that the run does not have.
            std::vector<std::vector<std::string>> arm_warnings;
            std::vector<std::set<std::string>> own;
            for (std::size_t k = 0; k < arms.size(); ++k)
            {
                own.push_back(arm_own_names(arms[k], *this, k));
                Settings r = arm_settings(arms[k], *this, s).resolve();
                arm_warnings.push_back(std::move(r.warnings));
                r.warnings.clear();
                s.arms[k] = std::move(r);
            }
            std::vector<std::string> kept;
            for (const auto &w : s.warnings)
            {
                bool everywhere = true;
                for (const auto &aw : arm_warnings)
                    everywhere = everywhere && contains(aw, w);
                if (everywhere)
                    kept.push_back(w);
            }
            const std::vector<std::string> run_kept = kept;
            for (std::size_t k = 0; k < arms.size(); ++k)
                for (const auto &w : arm_warnings[k])
                {
                    const std::string name = inactive_name(w);
                    if (name.empty() ? !contains(run_kept, w) : own[k].count(name) > 0)
                        kept.push_back("ensemble arm " + std::to_string(k) + ": " + w);
                }
            s.warnings = std::move(kept);
        }

        s.resolved = true;
        return s;
    }
} // namespace modde
