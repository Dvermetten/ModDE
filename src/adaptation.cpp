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
        constexpr Float NO_SUCCESS_LOCATION = 0.5; // NL-SHADE-RSP code: slot value without successes
        constexpr Float LEHMER_GUARD = 1e-6;       // NL-SHADE-RSP code: |sum w x| <= 1e-6 gives 0.5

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

    void sample_parameters(Parameters &p, const OperatorScope &scope)
    {
        const auto &s = scope.s;
        const auto &m = s.modules;
        Memory &mem = scope.memory;
        const Index n = p.lambda;
        const Index H = mem.M_F.size();
        const bool shade = m.shade_F() || m.shade_CR();
        // Slots to draw from (EXTRA: one more than the memory has) and the fixed one (-1: none)
        const Index n_slots = H + (m.memory_fixed_slot == MemoryFixedSlot::EXTRA ? 1 : 0);
        const Index fixed = m.memory_fixed_slot == MemoryFixedSlot::NONE ? -1 : n_slots - 1;
        const Float sr_F_mean = SR_F_BASE + SR_F_GAIN * std::tanh(SR_F_SLOPE * p.stats.success_rate);

        if (scope.arm <= 0)
        {
            p.F_used.resize(n);
            p.CR_used.resize(n);
        }
        for (Index i = 0; i < n; ++i)
        {
            if (!scope.includes(p, i))
                continue;
            const Index r = shade ? p.rng.randint(n_slots) : 0; // one slot for F and CR

            // ---- CR ----
            switch (m.adaptation_method_CR)
            {
            case AdaptationCR::NONE: // an arm: its own CR0 (spec/ensemble.md §1)
                p.CR_used(i) = scope.arm < 0 ? p.pop.CR(i) : *s.CR0;
                break;
            case AdaptationCR::SHADE:
            case AdaptationCR::LSHADE:
            {
                const Float mcr = location(mem.M_CR, r, fixed);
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
            case AdaptationF::NONE: // an arm: its own F0
                p.F_used(i) = scope.arm < 0 ? p.pop.F(i) : *s.F0;
                break;
            case AdaptationF::SHADE:
            {
                Float loc = location(mem.M_F, r, fixed);
                Float x = p.rng.cauchy(loc, *s.shade_scale_F);
                while (x <= 0) // NEW_SLOT: a new slot for F only; SAME_SLOT: the same location (KI-50)
                {
                    if (m.shade_F_redraw == ShadeFRedraw::NEW_SLOT)
                        loc = location(mem.M_F, p.rng.randint(n_slots), fixed);
                    x = p.rng.cauchy(loc, *s.shade_scale_F);
                }
                mem.last_F = x; // NL-SHADE-RSP's recorded F (memory_code_rules = NL_SHADE_RSP)
                p.F_used(i) = std::min<Float>(x, 1.0);
                break;
            }
            case AdaptationF::SHADE_MODIFIED:
            {
                const Float loc = mem.M_F.mean();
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

        // Caps on the used values by budget progress (spec/adaptation.md §4): a lower bound on
        // CR and an upper bound on F (-inf / +inf: none)
        Float CR_floor = -INF, F_cap = INF;
        if (m.parameter_caps == ParameterCaps::JSO) // KI-21
        {
            const Float t = p.progress();
            if (t < 0.25)
                CR_floor = 0.7;
            else if (t < 0.5)
                CR_floor = 0.6;
            if (t < 0.6)
                F_cap = 0.7;
        }
        else if (m.parameter_caps == ParameterCaps::ILSHADE) // iL-SHADE code (CEC 2016)
        {
            const Float t = p.progress();
            if (t < 0.25)
                CR_floor = 0.5;
            else if (t < 0.5)
                CR_floor = 0.25;
            if (t < 0.25)
                F_cap = 0.7;
            else if (t < 0.5)
                F_cap = 0.8;
            else if (t < 0.75)
                F_cap = 0.9;
        }
        if (scope.arm < 0)
        {
            if (CR_floor > -INF)
                p.CR_used = p.CR_used.cwiseMax(CR_floor);
            if (F_cap < INF)
                p.F_used = p.F_used.cwiseMin(F_cap);
        }
        else if (CR_floor > -INF || F_cap < INF)
            for (Index i = 0; i < n; ++i)
                if (scope.includes(p, i))
                {
                    p.CR_used(i) = std::max(p.CR_used(i), CR_floor);
                    p.F_used(i) = std::min(p.F_used(i), F_cap);
                }

        // Crossover-rate sorting (spec/adaptation.md §4a): the sorted CRs go to the individuals by
        // fitness rank, the smallest to the best (NL-SHADE-RSP, NL-SHADE-LBC code); within an arm,
        // among the arm's individuals
        if (m.CR_sorting && m.shade_CR() && n > 1)
        {
            Indices order = p.pop.argsort();
            if (scope.arm >= 0)
                order.erase(std::remove_if(order.begin(), order.end(),
                                           [&](Index i) { return !scope.includes(p, i); }),
                            order.end());
            const auto k_n = static_cast<Index>(order.size());
            Vector sorted(k_n);
            for (Index k = 0; k < k_n; ++k)
                sorted(k) = p.CR_used(order[static_cast<size_t>(k)]);
            std::sort(sorted.begin(), sorted.end());
            for (Index k = 0; k < k_n; ++k)
                p.CR_used(order[static_cast<size_t>(k)]) = sorted(k);
        }
    }

    void commit_jde(Parameters &p, const OperatorScope &scope)
    {
        const auto &m = scope.s.modules;
        if (m.adaptation_method_F != AdaptationF::JDE && m.adaptation_method_CR != AdaptationCR::JDE)
            return;
        for (Index i = 0; i < p.lambda; ++i)
        {
            if (!p.success.W[static_cast<size_t>(i)] || !scope.includes(p, i))
                continue;
            if (m.adaptation_method_F == AdaptationF::JDE)
                p.pop.F(i) = p.F_used(i);
            if (m.adaptation_method_CR == AdaptationCR::JDE)
                p.pop.CR(i) = p.CR_used(i);
        }
    }

    namespace
    {
        //! Memory weights of the successes at positions `js` of the success record (nullptr: all),
        //! normalised to sum 1 (spec/adaptation.md §2, step 1).
        Vector memory_weights(const Parameters &p, MemoryWeights kind, const std::vector<Index> *js, const Vector &delta_f)
        {
            const auto &rec = p.success;
            const Index k = delta_f.size();
            Vector w;
            switch (kind)
            {
            case MemoryWeights::IMPROVEMENT:
            {
                // Improvements of a parent with f = +inf have an infinite gain; they are left out
                // (weight 0), or, if all gains are infinite, all weigh the same. This keeps NaN out
                // of the memories. Finite gains are divided by their maximum first, so that their
                // sum cannot overflow.
                const auto finite = delta_f.array().isFinite();
                w = finite.any() ? Vector(finite.select(delta_f.array(), 0.0).matrix()) : Vector(Vector::Ones(k));
                break;
            }
            case MemoryWeights::DISTANCE: // DISH: distance between the successful trial and its parent
                w.resize(k);
                for (Index j = 0; j < k; ++j)
                {
                    const Index q = js ? (*js)[static_cast<size_t>(j)] : j;
                    w(j) = (p.U_corrected.col(rec.S[static_cast<size_t>(q)]) - rec.replaced.col(q)).norm();
                }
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

    void update_memory(Parameters &p, const OperatorScope &scope)
    {
        const auto &m = scope.s.modules;
        if (!(m.shade_F() || m.shade_CR()))
            return;
        auto &mem = scope.memory;
        // No successes: keep the slot, or set it to 0.5 without advancing (NL-SHADE-RSP code)
        auto no_success = [&]
        {
            if (m.memory_code_rules == MemoryCodeRules::NL_SHADE_RSP)
            {
                mem.M_F(mem.k) = NO_SUCCESS_LOCATION;
                mem.M_CR(mem.k) = NO_SUCCESS_LOCATION;
            }
        };
        if (p.success.S.empty())
            return no_success();
        const auto &rec = p.success;
        // An arm learns from the successes of its individuals (in the order of the record);
        // without an ensemble from all of them, without copies.
        std::vector<Index> js;
        Vector sub_F, sub_CR, sub_df;
        if (scope.arm >= 0)
        {
            for (size_t j = 0; j < rec.S.size(); ++j)
                if (scope.includes(p, rec.S[j]))
                    js.push_back(static_cast<Index>(j));
            if (js.empty())
                return no_success();
            const auto k = static_cast<Index>(js.size());
            sub_F.resize(k);
            sub_CR.resize(k);
            sub_df.resize(k);
            for (Index j = 0; j < k; ++j)
            {
                const Index q = js[static_cast<size_t>(j)];
                sub_F(j) = rec.S_F(q);
                sub_CR(j) = rec.S_CR(q);
                sub_df(j) = rec.delta_f(q);
            }
        }
        const bool all = scope.arm < 0;
        const Vector &S_F = all ? rec.S_F : sub_F;
        const Vector &S_CR = all ? rec.S_CR : sub_CR;
        const Vector &delta_f = all ? rec.delta_f : sub_df;
        const Vector w = memory_weights(p, m.memory_weights, all ? nullptr : &js, delta_f);
        const Float c = *scope.s.memory_learning_rate;
        auto smooth = [c](Float old, Float fresh) { return c == 1.0 ? fresh : (1 - c) * old + c * fresh; };

        if (m.adaptation_method_F == AdaptationF::SHADE && m.memory_code_rules == MemoryCodeRules::NL_SHADE_RSP)
            // NL-SHADE-RSP code (KI-54 (5)): every success records the same F, whose Lehmer mean is
            // that F; the code's guard gives 0.5 for a mean of at most 1e-6
            mem.M_F(mem.k) = smooth(mem.M_F(mem.k), mem.last_F > LEHMER_GUARD ? mem.last_F : NO_SUCCESS_LOCATION);
        else if (m.shade_F()) // weighted Lehmer mean (KI-20)
            mem.M_F(mem.k) = smooth(mem.M_F(mem.k), (w.array() * S_F.array().square()).sum() /
                                                        (w.array() * S_F.array()).sum());

        if (m.adaptation_method_CR == AdaptationCR::SHADE)
            mem.M_CR(mem.k) = smooth(mem.M_CR(mem.k), (w.array() * S_CR.array()).sum());
        else if (m.adaptation_method_CR == AdaptationCR::LSHADE)
        {
            const bool none = S_CR.maxCoeff() == 0.0;
            const Float lehmer = none ? 0.0
                                      : (w.array() * S_CR.array().square()).sum() /
                                            (w.array() * S_CR.array()).sum();
            Float &slot = mem.M_CR(mem.k);
            if (m.memory_code_rules == MemoryCodeRules::NL_SHADE_RSP) // NL-SHADE-RSP code: no terminal value
            {
                const Float sum = (w.array() * S_CR.array()).sum();
                slot = smooth(slot, sum > LEHMER_GUARD ? (w.array() * S_CR.array().square()).sum() / sum
                                                       : NO_SUCCESS_LOCATION);
            }
            else if (m.memory_terminal_CR == MemoryTerminalCR::STICKY)
                slot = std::isnan(slot) || none ? NaN : smooth(slot, lehmer); // terminal stays terminal
            else
                slot = smooth(slot, none ? NUMERIC_TERMINAL : lehmer); // the codes' -1, smoothed like any value
        }
        mem.k = (mem.k + 1) % mem.M_F.size();
    }
} // namespace modde
