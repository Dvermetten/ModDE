#pragma once

#include <cstddef>

namespace modde
{
    // Module options. Names and order match src/modde/_registry.py
    // (the first option is the default).

    enum class BaseSampler
    {
        UNIFORM,
        GAUSSIAN,
        SOBOL,
        HALTON,
        LHS
    };

    enum class OppositionalInitialization
    {
        NONE,
        OPPOSITE,
        QUASI_OPPOSITE
    };

    enum class MutationBase
    {
        RAND,
        BEST,
        TARGET
    };

    enum class MutationReference
    {
        NONE,
        RAND,
        BEST,
        PBEST
    };

    enum class PbestSampling
    {
        RANDOM,
        FIXED,
        LINEAR,
        SUCCESS_RATE
    };

    //! How the population members of the difference vectors are drawn (spec/mutation.md §4).
    enum class DonorSelection
    {
        UNIFORM,
        LINEAR_RANK,
        EXP_RANK
    };

    //! Which difference-vector members the rank-based selection applies to.
    enum class DonorSelectionRoles
    {
        R1,
        R2,
        BOTH
    };

    //! Scale of the '-to-X' reference term: F (with the jSO weight), or K ~ U(0, 1) per
    //! individual (CoDE, MPEDE code) or per coordinate (EPSDE code).
    enum class ReferenceScale
    {
        F,
        UNIFORM,
        UNIFORM_PER_COORDINATE
    };

    //! Where the archive member x~_r2 comes from: uniformly from P u A (UNION), or from A with
    //! NL-SHADE-RSP's adaptive probability p_A (ADAPTIVE, spec/selection_archive.md §4).
    enum class ArchiveSelection
    {
        UNION,
        ADAPTIVE
    };

    enum class ArchiveContent
    {
        PARENTS,
        TRIALS
    };

    //! BIN_EXP: exponential with probability crossover_exp_prob, else binomial, drawn once per
    //! generation for the whole population (NL-SHADE-RSP code).
    enum class CrossoverType
    {
        BIN,
        EXP,
        BIN_EXP,
        NONE //!< the trial is the donor (CoDE, MPEDE, EPSDE current-to-rand code)
    };

    //! CR of the binomial crossover under BIN_EXP: the individual's CR, or NL-SHADE-RSP's ramp
    //! (0 in the first half of the budget, then rising linearly to 1).
    enum class CrossoverBinCR
    {
        ADAPTED,
        RAMP
    };

    //! Individuals whose covariance gives the eigenbasis: all, the best fraction (CoBiDE), or the
    //! fraction nearest to the best individual (LSHADE-cnEpSin).
    enum class EigenSubset
    {
        ALL,
        BEST,
        NEAREST_BEST
    };

    enum class BoundCorrectionType
    {
        SATURATE,
        NONE,
        UNIF_RESAMPLE,
        COTN,
        TOROIDAL,
        MIRROR,
        HVB,
        EXPC_TARGET,
        EXPC_CENTER,
        EXPS
    };

    enum class AdaptationF
    {
        NONE,
        SHADE,
        SHADE_MODIFIED,
        JDE,
        SUCCESS_RATE
    };

    enum class AdaptationCR
    {
        NONE,
        SHADE,
        LSHADE,
        JDE
    };

    //! How a non-positive SHADE F is redrawn (spec/adaptation.md §2, KI-50).
    enum class ShadeFRedraw
    {
        NEW_SLOT,
        SAME_SLOT
    };

    //! Weights of the successful values in the memory update.
    enum class MemoryWeights
    {
        IMPROVEMENT,
        DISTANCE,
        EQUAL
    };

    //! Representation of L-SHADE's terminal CR value.
    enum class MemoryTerminalCR
    {
        STICKY,
        NUMERIC,
        RESET //!< no terminal value: a record with (weighted) CR sum <= 1e-6 gives 0.5 (NL-SHADE-RSP code)
    };

    //! Memory update in a generation without successes: keep the slot, or set it to F = CR = 0.5
    //! without advancing (NL-SHADE-RSP code).
    enum class MemoryNoSuccess
    {
        KEEP,
        RESET
    };

    //! F value recorded for a successful trial: its own F, or the untruncated F drawn last in the
    //! generation for every success (NL-SHADE-RSP code, KI-54 (5)).
    enum class MemoryFRecord
    {
        SAMPLED,
        LAST
    };

    //! Limits on F and CR by budget progress (spec/adaptation.md §4): none, jSO's or iL-SHADE's.
    enum class ParameterCaps
    {
        NONE,
        JSO,
        ILSHADE
    };

    //! A memory slot that always gives F = CR = 0.9: none, the last of the H slots (jSO,
    //! iL-SHADE), or an extra slot H + 1 (LSHADE-RSP).
    enum class MemoryFixedSlot
    {
        NONE,
        LAST,
        EXTRA
    };

    //! CR value recorded for a successful trial: the sampled CR or the fraction of coordinates
    //! actually taken from the donor (L-SRTDE).
    enum class MemoryCRRecord
    {
        SAMPLED,
        ACTUAL
    };

    enum class PopulationReduction
    {
        NONE,
        LINEAR,
        NONLINEAR
    };

    //! Ensemble: how the individuals get their arm each generation (spec/ensemble.md).
    enum class EnsembleAssignment
    {
        ROULETTE, //!< one draw per individual (IMODE, mLSHADE-RL)
        SUS,      //!< stochastic universal sampling, shuffled (SaDE)
        SHARES    //!< group sizes from the shares, random members (MPEDE)
    };

    //! Ensemble: how the arms are credited after selection (spec/ensemble.md).
    enum class EnsembleCredit
    {
        SUCCESS_RATE, //!< selected / evaluated trials over a window, + floor (SaDE)
        IMPROVEMENT,  //!< mean relative improvement, clipped to [floor, 1 - floor] (IMODE)
        REWARD,       //!< periodic: the best arm gets the reward share, every arm keeps floor (MPEDE)
        NONE          //!< equal, fixed probabilities
    };

    //! All module switches (D-A6). Defaults = classic DE/rand/1/bin (D-D2).
    struct Modules
    {
        BaseSampler base_sampler = BaseSampler::UNIFORM;
        OppositionalInitialization oppositional_initialization = OppositionalInitialization::NONE;
        MutationBase mutation_base = MutationBase::RAND;
        MutationReference mutation_reference = MutationReference::NONE;
        std::size_t mutation_n_comps = 1;
        PbestSampling pbest_sampling = PbestSampling::RANDOM;
        bool pbest_exclude_target = false;
        DonorSelection donor_selection = DonorSelection::UNIFORM;
        DonorSelectionRoles donor_selection_roles = DonorSelectionRoles::BOTH;
        bool mutation_use_weighted_F = false;
        ReferenceScale mutation_reference_scale = ReferenceScale::F;
        bool mutation_ordered_donors = false;
        bool use_archive = false;
        ArchiveSelection archive_selection = ArchiveSelection::UNION;
        ArchiveContent archive_content = ArchiveContent::PARENTS;
        CrossoverType crossover = CrossoverType::BIN;
        CrossoverBinCR crossover_bin_CR = CrossoverBinCR::ADAPTED;
        bool crossover_exp_wrap = true;
        bool eigen_crossover = false;
        EigenSubset eigen_crossover_subset = EigenSubset::ALL;
        BoundCorrectionType bound_correction = BoundCorrectionType::SATURATE;
        AdaptationF adaptation_method_F = AdaptationF::NONE;
        AdaptationCR adaptation_method_CR = AdaptationCR::NONE;
        ShadeFRedraw shade_F_redraw = ShadeFRedraw::NEW_SLOT;
        MemoryWeights memory_weights = MemoryWeights::IMPROVEMENT;
        MemoryFixedSlot memory_fixed_slot = MemoryFixedSlot::NONE;
        MemoryCRRecord memory_CR_record = MemoryCRRecord::SAMPLED;
        MemoryTerminalCR memory_terminal_CR = MemoryTerminalCR::STICKY;
        MemoryNoSuccess memory_no_success = MemoryNoSuccess::KEEP;
        MemoryFRecord memory_F_record = MemoryFRecord::SAMPLED;
        bool CR_sorting = false;
        ParameterCaps parameter_caps = ParameterCaps::NONE;
        PopulationReduction population_reduction = PopulationReduction::NONE;
        bool restarts = false;
        bool restart_keep_best = false;
        bool oppositional_generation = false;
        EnsembleAssignment ensemble_assignment = EnsembleAssignment::ROULETTE;
        EnsembleCredit ensemble_credit = EnsembleCredit::SUCCESS_RATE;
        //! Ensemble: the arms share the run's F/CR control and memory (else each arm has its own).
        bool ensemble_shared_FCR = false;

        bool shade_F() const
        {
            return adaptation_method_F == AdaptationF::SHADE || adaptation_method_F == AdaptationF::SHADE_MODIFIED;
        }
        bool shade_CR() const
        {
            return adaptation_method_CR == AdaptationCR::SHADE || adaptation_method_CR == AdaptationCR::LSHADE;
        }
    };
} // namespace modde
