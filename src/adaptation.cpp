// F / CR control: dev/spec/adaptation.md.

#include <algorithm>
#include <cmath>

#include "modde/operators.hpp"

namespace modde
{
    namespace
    {
        constexpr Float FIXED_SLOT_LOCATION = 0.9; // iL-SHADE / jSO code
        constexpr Float NUMERIC_TERMINAL = -1.0;   // terminal CR value of the L-SHADE / jSO code

        //! Location of slot r for F or CR. With a fixed slot, r == fixed gives 0.9: fixed is the
        //! last of the H slots (LAST) or the extra slot H (EXTRA), or -1 without a fixed slot.
        inline Float location(const Vector &M, Index r, Index fixed)
        {
            return r == fixed ? FIXED_SLOT_LOCATION : M(r);
        }

        //! L-SRTDE: F ~ N(0.4 + 0.25 tanh(5 SR), 0.02), redrawn until in [0, 1].
        constexpr Float SR_F_BASE = 0.4, SR_F_GAIN = 0.25, SR_F_SLOPE = 5.0, SR_F_SIGMA = 0.02;

        //! L-SHADE terminal CR slot: NaN (STICKY) or a negative value (NUMERIC).
        inline bool terminal(Float mcr) { return std::isnan(mcr) || mcr < 0; }
    } // namespace

    void sample_parameters(Parameters &p)
    {
        const auto &m = p.modules;
        const auto &s = p.settings;
        const Index n = p.lambda;
        const Index H = p.memory.M_F.size();
        const bool shade = m.shade_F() || m.shade_CR();
        // Slots to draw from (EXTRA: one more than the memory has) and the fixed one (-1: none)
        const Index n_slots = H + (m.memory_fixed_slot == MemoryFixedSlot::EXTRA ? 1 : 0);
        const Index fixed = m.memory_fixed_slot == MemoryFixedSlot::NONE ? -1 : n_slots - 1;
        const Float sr_F_mean = SR_F_BASE + SR_F_GAIN * std::tanh(SR_F_SLOPE * p.stats.success_rate);

        p.F_used.resize(n);
        p.CR_used.resize(n);
        for (Index i = 0; i < n; ++i)
        {
            const Index r = shade ? p.rng.randint(n_slots) : 0; // one slot for F and CR

            // ---- CR ----
            switch (m.adaptation_method_CR)
            {
            case AdaptationCR::NONE:
                p.CR_used(i) = p.pop.CR(i);
                break;
            case AdaptationCR::SHADE:
            case AdaptationCR::LSHADE:
            {
                const Float mcr = location(p.memory.M_CR, r, fixed);
                p.CR_used(i) = terminal(mcr) ? 0.0 : std::clamp(p.rng.normal(mcr, *s.shade_scale_CR), 0.0, 1.0);
                break;
            }
            case AdaptationCR::JDE:
                p.CR_used(i) = p.rng.uniform() < *s.jde_tau_CR ? p.rng.uniform() : p.pop.CR(i);
                break;
            }

            // ---- F ----
            switch (m.adaptation_method_F)
            {
            case AdaptationF::NONE:
                p.F_used(i) = p.pop.F(i);
                break;
            case AdaptationF::SHADE:
            {
                Float loc = location(p.memory.M_F, r, fixed);
                Float x = p.rng.cauchy(loc, *s.shade_scale_F);
                while (x <= 0) // NEW_SLOT: a new slot for F only; SAME_SLOT: the same location (KI-50)
                {
                    if (m.shade_F_redraw == ShadeFRedraw::NEW_SLOT)
                        loc = location(p.memory.M_F, p.rng.randint(n_slots), fixed);
                    x = p.rng.cauchy(loc, *s.shade_scale_F);
                }
                p.F_used(i) = std::min<Float>(x, 1.0);
                break;
            }
            case AdaptationF::SHADE_MODIFIED:
            {
                const Float loc = p.memory.M_F.mean();
                Float x = p.rng.cauchy(loc, *s.shade_scale_F);
                while (x <= 0)
                    x = p.rng.cauchy(loc, *s.shade_scale_F);
                p.F_used(i) = std::min<Float>(x, 1.0);
                break;
            }
            case AdaptationF::JDE:
                p.F_used(i) = p.rng.uniform() < *s.jde_tau_F ? *s.jde_F_lower + p.rng.uniform() * *s.jde_F_width
                                                            : p.pop.F(i);
                break;
            case AdaptationF::SUCCESS_RATE:
            {
                Float x = p.rng.normal(sr_F_mean, SR_F_SIGMA);
                while (x < 0 || x > 1)
                    x = p.rng.normal(sr_F_mean, SR_F_SIGMA);
                p.F_used(i) = x;
                break;
            }
            }
        }

        // Caps on the used values by budget progress (spec/adaptation.md §4)
        if (m.use_jso_caps) // KI-21
        {
            const Float t = p.progress();
            if (t < 0.25)
                p.CR_used = p.CR_used.cwiseMax(0.7);
            else if (t < 0.5)
                p.CR_used = p.CR_used.cwiseMax(0.6);
            if (t < 0.6)
                p.F_used = p.F_used.cwiseMin(0.7);
        }
        else if (m.use_ilshade_caps) // iL-SHADE code (CEC 2016)
        {
            const Float t = p.progress();
            if (t < 0.25)
                p.CR_used = p.CR_used.cwiseMax(0.5);
            else if (t < 0.5)
                p.CR_used = p.CR_used.cwiseMax(0.25);
            if (t < 0.25)
                p.F_used = p.F_used.cwiseMin(0.7);
            else if (t < 0.5)
                p.F_used = p.F_used.cwiseMin(0.8);
            else if (t < 0.75)
                p.F_used = p.F_used.cwiseMin(0.9);
        }

        // Crossover-rate sorting (spec/adaptation.md §4a): the sorted CRs go to the individuals by
        // fitness rank, the smallest to the best (NL-SHADE-RSP, NL-SHADE-LBC code)
        if (m.CR_sorting && m.shade_CR() && n > 1)
        {
            const Indices order = p.pop.argsort();
            Vector sorted = p.CR_used;
            std::sort(sorted.begin(), sorted.end());
            for (Index k = 0; k < n; ++k)
                p.CR_used(order[static_cast<size_t>(k)]) = sorted(k);
        }
    }

    void commit_jde(Parameters &p)
    {
        const auto &m = p.modules;
        for (Index i = 0; i < p.lambda; ++i)
        {
            if (!p.success.W[static_cast<size_t>(i)])
                continue;
            if (m.adaptation_method_F == AdaptationF::JDE)
                p.pop.F(i) = p.F_used(i);
            if (m.adaptation_method_CR == AdaptationCR::JDE)
                p.pop.CR(i) = p.CR_used(i);
        }
    }

    namespace
    {
        //! Memory weights, normalised to sum 1 (spec/adaptation.md §2, step 1).
        Vector memory_weights(const Parameters &p)
        {
            const auto &rec = p.success;
            const Index k = rec.delta_f.size();
            Vector w;
            switch (p.modules.memory_weights)
            {
            case MemoryWeights::IMPROVEMENT:
            {
                // Improvements of a parent with f = +inf have an infinite gain; they are left out
                // (weight 0), or, if all gains are infinite, all weigh the same. This keeps NaN out
                // of the memories. Finite gains are divided by their maximum first, so that their
                // sum cannot overflow.
                const auto finite = rec.delta_f.array().isFinite();
                w = finite.any() ? Vector(finite.select(rec.delta_f.array(), 0.0).matrix())
                                 : Vector(Vector::Ones(k));
                break;
            }
            case MemoryWeights::DISTANCE: // DISH: distance between the successful trial and its parent
                w.resize(k);
                for (Index j = 0; j < k; ++j)
                    w(j) = (p.U_corrected.col(rec.S[static_cast<size_t>(j)]) - rec.replaced.col(j)).norm();
                if (!(w.maxCoeff() > 0) || !w.allFinite())
                    w = Vector::Ones(k);
                break;
            case MemoryWeights::EQUAL: // JADE: unweighted means
                w = Vector::Ones(k);
                break;
            }
            w /= w.maxCoeff();
            w /= w.sum();
            return w;
        }
    } // namespace

    void update_memory(Parameters &p)
    {
        const auto &m = p.modules;
        if (!(m.shade_F() || m.shade_CR()) || p.success.S.empty())
            return;
        const auto &rec = p.success;
        const Vector w = memory_weights(p);
        const Float c = *p.settings.memory_learning_rate;
        auto &mem = p.memory;
        auto smooth = [c](Float old, Float fresh) { return c == 1.0 ? fresh : (1 - c) * old + c * fresh; };

        if (m.shade_F()) // weighted Lehmer mean (KI-20)
            mem.M_F(mem.k) = smooth(mem.M_F(mem.k), (w.array() * rec.S_F.array().square()).sum() /
                                                        (w.array() * rec.S_F.array()).sum());

        if (m.adaptation_method_CR == AdaptationCR::SHADE)
            mem.M_CR(mem.k) = smooth(mem.M_CR(mem.k), (w.array() * rec.S_CR.array()).sum());
        else if (m.adaptation_method_CR == AdaptationCR::LSHADE)
        {
            const bool none = rec.S_CR.maxCoeff() == 0.0;
            const Float lehmer = none ? 0.0
                                      : (w.array() * rec.S_CR.array().square()).sum() /
                                            (w.array() * rec.S_CR.array()).sum();
            Float &slot = mem.M_CR(mem.k);
            if (m.memory_terminal_CR == MemoryTerminalCR::STICKY)
                slot = std::isnan(slot) || none ? NaN : smooth(slot, lehmer); // terminal stays terminal
            else
                slot = smooth(slot, none ? NUMERIC_TERMINAL : lehmer); // the codes' -1, smoothed like any value
        }
        mem.k = (mem.k + 1) % mem.M_F.size();
    }
} // namespace modde
