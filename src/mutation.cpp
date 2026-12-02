// Mutation: dev/spec/mutation.md.

#include <algorithm>
#include <cmath>

#include "modde/operators.hpp"

namespace modde
{
    void Mutation::apply(Parameters &p, const OperatorScope &scope)
    {
        const auto &s = scope.s;
        const auto &m = s.modules;
        const Matrix &X = p.pop.X;
        const Index n = p.lambda;
        const auto n_comps = static_cast<Index>(m.mutation_n_comps);
        const bool archive_term = m.use_archive && n_comps >= 1;
        const Index n_draw = static_cast<Index>(s.n_parents_needed()) - (archive_term ? 1 : 0);

        const Index best = p.pop.best();
        Indices order;
        if (m.mutation_reference == MutationReference::PBEST)
            order = p.pop.argsort();

        const Float t = p.progress(); // at the start of the generation

        // Weighted F (jSO) on the reference term only (KI-24)
        Float w = 1.0;
        if (m.mutation_use_weighted_F)
            w = t < 0.2 ? 0.7 : (t < 0.4 ? 0.8 : 1.2);

        // p-best pool size for FIXED / LINEAR p (spec/mutation.md §3)
        Index k_pool = 1;
        if (m.mutation_reference == MutationReference::PBEST && m.pbest_sampling != PbestSampling::RANDOM)
        {
            if (m.pbest_sampling == PbestSampling::FIXED)
                k_pool = std::clamp<Index>(std::llround(*s.pbest_rate * static_cast<Float>(n)), 1, n);
            else if (m.pbest_sampling == PbestSampling::LINEAR) // jSO / iL-SHADE code: at least 2
            {
                const Float p_t = *s.pbest_rate + (*s.pbest_rate_end - *s.pbest_rate) * t;
                k_pool = std::min<Index>(n, std::max<Index>(2, std::llround(p_t * static_cast<Float>(n))));
            }
            else // SUCCESS_RATE (L-SRTDE code): max(2, floor(λ · p_sr · exp(-decay · SR)))
            {
                const Float p_sr = *s.pbest_rate_sr * std::exp(-*s.pbest_rate_decay * p.stats.success_rate);
                k_pool = std::min<Index>(n, std::max<Index>(2, static_cast<Index>(p_sr * static_cast<Float>(n))));
            }
        }
        const bool exclude_target = m.pbest_exclude_target && t < 0.5; // iL-SHADE / jSO

        // Rank-based donor selection (spec/mutation.md §4): its own drawing path, so that the
        // uniform path below keeps its random stream. Rank 0 = best; weights n - k (LINEAR_RANK,
        // LSHADE-RSP code) or exp(-pressure k / n) (EXP_RANK, L-SRTDE / NL-SHADE-RSP code).
        const bool ranked = m.donor_selection != DonorSelection::UNIFORM && n_comps > 0;
        const bool rank_r1 = ranked && m.donor_selection_roles != DonorSelectionRoles::R2;
        const bool rank_r2 = ranked && m.donor_selection_roles != DonorSelectionRoles::R1;
        std::vector<Float> cdf;
        if (ranked)
        {
            if (order.empty())
                order = p.pop.argsort();
            cdf.resize(static_cast<size_t>(n));
            Float acc = 0;
            for (Index k = 0; k < n; ++k)
            {
                acc += m.donor_selection == DonorSelection::LINEAR_RANK
                           ? static_cast<Float>(n - k)
                           : std::exp(-*s.rank_pressure * static_cast<Float>(k) / static_cast<Float>(n));
                cdf[static_cast<size_t>(k)] = acc;
            }
        }
        Indices excluded, drawn; // ranked path: members that may not be drawn again, members drawn
        auto is_excluded = [&](Index r) { return std::find(excluded.begin(), excluded.end(), r) != excluded.end(); };
        auto draw = [&](bool by_rank)
        {
            Index r;
            do
            {
                if (by_rank)
                {
                    const Float u = p.rng.uniform() * cdf.back();
                    const auto k = std::upper_bound(cdf.begin(), cdf.end(), u) - cdf.begin();
                    r = order[static_cast<size_t>(std::min<std::ptrdiff_t>(k, n - 1))];
                }
                else
                    r = p.rng.randint(n);
            } while (is_excluded(r));
            excluded.push_back(r);
            drawn.push_back(r);
            return r;
        };

        if (scope.arm <= 0) // the first scope of the generation sizes the outputs
        {
            p.V.resize(p.d, n);
            p.last_parents.assign(static_cast<size_t>(n), {});
        }
        for (Index i = 0; i < n; ++i)
        {
            if (!scope.includes(p, i))
                continue;
            // Mutually distinct parents, all != i (KI-23)
            Indices parents;
            if (ranked)
            {
                excluded.assign(1, i);
                drawn.clear();
                // members before the difference vectors (rand base, rand reference): uniform
                const Index n_head = n_draw - 2 * n_comps + (archive_term ? 1 : 0);
                for (Index h = 0; h < n_head; ++h)
                    parents.push_back(draw(false));
            }
            else
                parents = p.rng.sample_distinct(n, n_draw, {i});
            size_t pos = 0;
            const Float Fi = p.F_used(i);

            auto v = p.V.col(i); // written in place, no temporaries
            switch (m.mutation_base)
            {
            case MutationBase::RAND:
                v = X.col(parents[pos++]);
                break;
            case MutationBase::BEST:
                v = X.col(best);
                break;
            case MutationBase::TARGET:
                v = X.col(i);
                break;
            }

            if (m.mutation_reference != MutationReference::NONE)
            {
                Index ref = best;
                switch (m.mutation_reference)
                {
                case MutationReference::RAND:
                    ref = parents[pos++];
                    break;
                case MutationReference::BEST:
                    ref = best;
                    break;
                case MutationReference::PBEST:
                {
                    Index k = k_pool;
                    if (m.pbest_sampling == PbestSampling::RANDOM)
                    {
                        const Float lo = 2.0 / static_cast<Float>(n);
                        const Float p_i = p.rng.uniform(lo, std::max(lo, *s.pbest_rate_max));
                        k = std::clamp<Index>(std::llround(p_i * static_cast<Float>(n)), 1, n);
                    }
                    ref = order[static_cast<size_t>(p.rng.randint(k))];
                    // pbest != target in the first half; impossible if the pool is {i} alone
                    while (exclude_target && ref == i && k > 1)
                        ref = order[static_cast<size_t>(p.rng.randint(k))];
                    break;
                }
                case MutationReference::NONE:
                    break;
                }
                v += (w * Fi) * (X.col(ref) - X.col(i));
                // ranked path: the difference vectors also avoid the reference if there is room
                // (LSHADE-RSP, L-SRTDE code: r1, r2 != pbest)
                if (ranked && !is_excluded(ref) && n - static_cast<Index>(excluded.size()) - 1 >= 2 * n_comps)
                    excluded.push_back(ref);
            }

            for (Index c = 0; c < n_comps && ranked; ++c) // rank-based path
            {
                const Index r1 = draw(rank_r1);
                if (c == 0 && archive_term)
                {
                    const Index a = p.archive.size();
                    if (rank_r2)
                    {
                        // LSHADE-RSP code: the archive with probability |A| / (|A| + λ), else by rank
                        if (p.rng.uniform() * static_cast<Float>(a + n) < static_cast<Float>(a))
                            v += Fi * (X.col(r1) - p.archive.members[static_cast<size_t>(p.rng.randint(a))]);
                        else
                            v += Fi * (X.col(r1) - X.col(draw(true)));
                    }
                    else // uniformly from P u A, as in the uniform path
                    {
                        Index r;
                        do
                            r = p.rng.randint(n + a);
                        while (r < n && is_excluded(r));
                        if (r < n)
                        {
                            excluded.push_back(r);
                            drawn.push_back(r);
                            v += Fi * (X.col(r1) - X.col(r));
                        }
                        else
                            v += Fi * (X.col(r1) - p.archive.members[static_cast<size_t>(r - n)]);
                    }
                }
                else
                    v += Fi * (X.col(r1) - X.col(draw(rank_r2)));
            }
            if (ranked)
            {
                p.last_parents[static_cast<size_t>(i)] = drawn;
                continue;
            }

            for (Index c = 0; c < n_comps; ++c) // KI-1: every term has its own pair
            {
                const Index r1 = parents[pos++];
                if (c == 0 && archive_term)
                {
                    // x~_r2 uniformly from P u A; population draws must differ from i and the parents (KI-27)
                    const Index total = n + p.archive.size();
                    Index r;
                    while (true)
                    {
                        r = p.rng.randint(total);
                        if (r >= n)
                            break;
                        if (r != i && std::find(parents.begin(), parents.end(), r) == parents.end())
                            break;
                    }
                    if (r < n)
                        v += Fi * (X.col(r1) - X.col(r));
                    else
                        v += Fi * (X.col(r1) - p.archive.members[static_cast<size_t>(r - n)]);
                }
                else
                {
                    const Index r2 = parents[pos++];
                    v += Fi * (X.col(r1) - X.col(r2));
                }
            }
            p.last_parents[static_cast<size_t>(i)] = parents;
        }
    }
} // namespace modde
