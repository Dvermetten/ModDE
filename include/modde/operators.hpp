#pragma once

#include <memory>

#include "modde/parameters.hpp"

namespace modde
{
    //! The configuration an operator runs with, and the individuals it applies to
    //! (spec/ensemble.md). Without an ensemble: the run's settings and memory, every
    //! individual. With one: an arm's settings and memory, the individuals assigned to it.
    struct OperatorScope
    {
        const Settings &s;
        Memory &memory;
        int arm = -1; //!< -1: every individual

        [[nodiscard]] bool includes(const Parameters &p, Index i) const
        {
            return arm < 0 || p.ensemble.arm_of[static_cast<size_t>(i)] == arm;
        }
    };

    //! Mutation (spec/mutation.md). Writes p.V for the individuals of the scope. Virtual so it
    //! can become a Python-overridable hook (D-A8).
    class Mutation
    {
    public:
        virtual ~Mutation() = default;
        virtual void apply(Parameters &p, const OperatorScope &scope);
    };

    //! Crossover (spec/crossover.md). Writes p.U for the individuals of the scope.
    void apply_crossover(Parameters &p, const OperatorScope &scope);

    //! Bound correction of a single out-of-bounds coordinate in normalised
    //! space (spec/bound_correction.md). `b` = violated bound (0 or 1),
    //! `tau` = normalised coordinate of the parent.
    class BoundCorrection
    {
    public:
        virtual ~BoundCorrection() = default;
        [[nodiscard]] virtual bool enabled() const { return true; }
        virtual Float repair(Float y, int b, Float tau, Rng &rng) const = 0;
    };

    std::shared_ptr<BoundCorrection> make_bound_correction(BoundCorrectionType type, Float hvb_alpha);

    //! Applies `bc` to p.U, writing p.U_corrected, p.corrected, p.CS, p.ED.
    void apply_bound_correction(Parameters &p, const BoundCorrection &bc);

    //! Step 0: F~, CR~ of this generation for the individuals of the scope (spec/adaptation.md).
    void sample_parameters(Parameters &p, const OperatorScope &scope);

    //! jDE keep-on-success commit; called at selection, before any reordering.
    void commit_jde(Parameters &p, const OperatorScope &scope);

    //! Ensemble: assign every individual an arm for this generation (spec/ensemble.md).
    void assign_arms(Parameters &p);

    //! Ensemble: credit the arms from this generation's selection (spec/ensemble.md).
    void credit_arms(Parameters &p);

    //! SHADE memory update from the successes of the scope's individuals (spec/adaptation.md §2).
    void update_memory(Parameters &p, const OperatorScope &scope);
} // namespace modde
