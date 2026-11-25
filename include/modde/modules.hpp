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
        LINEAR
    };

    enum class ArchiveContent
    {
        PARENTS,
        TRIALS
    };

    enum class CrossoverType
    {
        BIN,
        EXP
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
        JDE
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
        NUMERIC
    };

    enum class PopulationReduction
    {
        NONE,
        LINEAR,
        NONLINEAR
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
        bool mutation_use_weighted_F = false;
        bool use_archive = false;
        ArchiveContent archive_content = ArchiveContent::PARENTS;
        CrossoverType crossover = CrossoverType::BIN;
        bool eigenvalue_crossover = false;
        BoundCorrectionType bound_correction = BoundCorrectionType::SATURATE;
        AdaptationF adaptation_method_F = AdaptationF::NONE;
        AdaptationCR adaptation_method_CR = AdaptationCR::NONE;
        ShadeFRedraw shade_F_redraw = ShadeFRedraw::NEW_SLOT;
        MemoryWeights memory_weights = MemoryWeights::IMPROVEMENT;
        bool memory_fixed_slot = false;
        MemoryTerminalCR memory_terminal_CR = MemoryTerminalCR::STICKY;
        bool use_jso_caps = false;
        bool use_ilshade_caps = false;
        PopulationReduction population_reduction = PopulationReduction::NONE;
        bool restarts = false;
        bool restart_keep_best = false;
        bool oppositional_generation = false;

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
