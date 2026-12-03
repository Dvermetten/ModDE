// Operator ensembles: dev/spec/ensemble.md.
//
// K arms (operator configurations) share one population. Every generation each individual
// gets an arm (assignment rule); after selection the arms are credited from their trials
// (credit rule), which sets the probabilities of the next assignment. Rules and constants
// follow the authors' code of SaDE, MPEDE and IMODE (KI-56).

#include <algorithm>
#include <cmath>

#include "modde/operators.hpp"

namespace modde
{
    namespace
    {
        //! Arm counts summing to n, proportional to `share` (largest remainder; ties: lower arm).
        std::vector<Index> counts_for(const Vector &share, Index n)
        {
            const Index K = share.size();
            const Vector exact = share / share.sum() * static_cast<Float>(n);
            std::vector<Index> count(static_cast<size_t>(K));
            Index total = 0;
            for (Index k = 0; k < K; ++k)
            {
                count[static_cast<size_t>(k)] = static_cast<Index>(std::floor(exact(k)));
                total += count[static_cast<size_t>(k)];
            }
            while (total < n)
            {
                Index best = 0;
                Float best_rest = -1;
                for (Index k = 0; k < K; ++k)
                {
                    const Float rest = exact(k) - static_cast<Float>(count[static_cast<size_t>(k)]);
                    if (rest > best_rest)
                    {
                        best_rest = rest;
                        best = k;
                    }
                }
                ++count[static_cast<size_t>(best)];
                ++total;
            }
            return count;
        }

        //! Fill `arm_of` (in this order) with count[k] copies of k.
        void fill_by_counts(std::vector<int> &labels, const std::vector<Index> &count)
        {
            labels.clear();
            for (size_t k = 0; k < count.size(); ++k)
                labels.insert(labels.end(), static_cast<size_t>(count[k]), static_cast<int>(k));
        }
    } // namespace

    void EnsembleState::reset(Index K)
    {
        probability = Vector::Constant(K, 1.0 / static_cast<Float>(K));
        history.clear();
        reward_arm = 0; // MPEDE code: the first arm starts with the reward share
        reward_improvement = Vector::Constant(K, REWARD_IMPROVEMENT0);
        reward_trials = Vector::Constant(K, REWARD_TRIALS0);
        reward_generations = 0;
    }

    Vector EnsembleState::shares(Float floor) const
    {
        if (reward)
        {
            // MPEDE: every arm keeps a share `floor` (its indicator group), the leader gets the rest
            Vector s = Vector::Constant(probability.size(), floor);
            s(reward_arm) += 1.0 - floor * static_cast<Float>(probability.size());
            return s;
        }
        return probability;
    }

    void assign_arms(Parameters &p)
    {
        auto &e = p.ensemble;
        const auto &s = p.settings;
        const Index n = p.lambda;
        const auto K = static_cast<Index>(e.arms.size());
        const Vector share = e.shares(*s.ensemble_floor);
        e.arm_of.resize(static_cast<size_t>(n));

        switch (s.modules.ensemble_assignment)
        {
        case EnsembleAssignment::ROULETTE: // IMODE, mLSHADE-RL code: one draw per individual
        {
            Vector cdf(K);
            Float acc = 0;
            for (Index k = 0; k < K; ++k)
                cdf(k) = acc += share(k);
            for (Index i = 0; i < n; ++i)
            {
                const Float u = p.rng.uniform() * acc;
                Index k = 0;
                while (k < K - 1 && u >= cdf(k))
                    ++k;
                e.arm_of[static_cast<size_t>(i)] = static_cast<int>(k);
            }
            break;
        }
        case EnsembleAssignment::SUS: // SaDE code: stochastic universal sampling, then shuffled
        {
            const Vector q = share / share.sum();
            const Float step = 1.0 / static_cast<Float>(n);
            Float pointer = p.rng.uniform() * step;
            Float acc = q(0);
            Index k = 0;
            std::vector<int> labels(static_cast<size_t>(n));
            for (Index i = 0; i < n; ++i, pointer += step)
            {
                while (k < K - 1 && pointer >= acc)
                    acc += q(++k);
                labels[static_cast<size_t>(i)] = static_cast<int>(k);
            }
            const Indices perm = p.rng.permutation(n);
            for (Index i = 0; i < n; ++i)
                e.arm_of[static_cast<size_t>(perm[static_cast<size_t>(i)])] = labels[static_cast<size_t>(i)];
            break;
        }
        case EnsembleAssignment::SHARES: // MPEDE code: group sizes from the shares, random members
        {
            std::vector<int> labels;
            fill_by_counts(labels, counts_for(share, n));
            const Indices perm = p.rng.permutation(n);
            for (Index i = 0; i < n; ++i)
                e.arm_of[static_cast<size_t>(perm[static_cast<size_t>(i)])] = labels[static_cast<size_t>(i)];
            break;
        }
        }
    }

    void credit_arms(Parameters &p)
    {
        auto &e = p.ensemble;
        const auto &s = p.settings;
        const auto &rec = p.success;
        const auto K = static_cast<Index>(e.arms.size());
        const Float floor = *s.ensemble_floor;
        const auto window = static_cast<std::size_t>(*s.ensemble_window);

        // This generation per arm: evaluated trials, selected trials (ties included, SaDE),
        // relative improvements max(0, Δf) / |f_parent| (IMODE) and absolute improvements (MPEDE).
        EnsembleState::Generation g;
        g.trials = Vector::Zero(K);
        g.selected = Vector::Zero(K);
        g.relative = Vector::Zero(K);
        g.absolute = Vector::Zero(K);
        for (Index i = 0; i < p.n_trials_evaluated; ++i)
        {
            const auto k = e.arm_of[static_cast<size_t>(i)];
            g.trials(k) += 1;
            g.selected(k) += rec.W[static_cast<size_t>(i)] ? 1 : 0;
        }
        for (size_t j = 0; j < rec.S.size(); ++j)
        {
            const auto k = e.arm_of[static_cast<size_t>(rec.S[j])];
            const Float df = rec.delta_f(static_cast<Index>(j));
            const Float parent = std::abs(rec.f_parent(static_cast<Index>(j)));
            if (std::isfinite(df))
            {
                g.absolute(k) += df;
                g.relative(k) += parent > 0 ? df / parent : 0.0;
            }
        }

        switch (s.modules.ensemble_credit)
        {
        case EnsembleCredit::SUCCESS_RATE:
        {
            // SaDE code: p_k ∝ ns / (ns + nf) + ε over the last `window` generations (learning
            // period); uniform until `window` generations have passed; ε alone without trials.
            e.history.push_back(std::move(g));
            if (e.history.size() > window)
                e.history.pop_front();
            if (e.history.size() < window)
                break;
            Vector score(K);
            for (Index k = 0; k < K; ++k)
            {
                Float trials = 0, selected = 0;
                for (const auto &h : e.history)
                {
                    trials += h.trials(k);
                    selected += h.selected(k);
                }
                score(k) = (trials > 0 ? selected / trials : 0.0) + floor;
            }
            const Float total = score.sum();
            if (total > 0 && std::isfinite(total)) // floor = 0 and no selected trial: all scores 0
                e.probability = score / total;
            else
                e.probability.setConstant(1.0 / static_cast<Float>(K));
            break;
        }
        case EnsembleCredit::IMPROVEMENT:
        {
            // IMODE code: S_k = mean relative improvement of the arm's trials; p_k = S_k / ΣS
            // clipped to [floor, 1 - floor], not renormalised; uniform if any arm has S_k = 0.
            e.history.push_back(std::move(g));
            if (e.history.size() > window)
                e.history.pop_front();
            Vector score = Vector::Zero(K);
            for (Index k = 0; k < K; ++k)
            {
                Float trials = 0, relative = 0;
                for (const auto &h : e.history)
                {
                    trials += h.trials(k);
                    relative += h.relative(k);
                }
                score(k) = trials > 0 ? relative / trials : 0.0;
            }
            // (a parent with f near 0 can give an infinite relative gain: uniform as well)
            if ((score.array() > 0).all() && score.allFinite() && std::isfinite(score.sum()))
                e.probability = (score / score.sum()).cwiseMax(floor).cwiseMin(1.0 - floor);
            else
                e.probability.setConstant(1.0 / static_cast<Float>(K));
            break;
        }
        case EnsembleCredit::REWARD:
        {
            // MPEDE code: every `window` generations the arm with the largest
            // Σ improvement / Σ trials gets the reward share (ties at random); the sums then
            // restart from 0.1 and 1.
            e.reward_improvement += g.absolute;
            e.reward_trials += g.trials;
            if (++e.reward_generations < window)
                break;
            const Vector ratio = e.reward_improvement.cwiseQuotient(e.reward_trials);
            const Float top = ratio.maxCoeff();
            Indices leaders;
            for (Index k = 0; k < K; ++k)
                if (ratio(k) == top)
                    leaders.push_back(k);
            e.reward_arm = leaders.size() == 1 ? leaders[0]
                                               : leaders[static_cast<size_t>(p.rng.randint(static_cast<Index>(leaders.size())))];
            e.reward_improvement.setConstant(EnsembleState::REWARD_IMPROVEMENT0);
            e.reward_trials.setConstant(EnsembleState::REWARD_TRIALS0);
            e.reward_generations = 0;
            break;
        }
        case EnsembleCredit::NONE: // fixed, equal probabilities
            break;
        }
    }
} // namespace modde
