// Crossover: dev/spec/crossover.md.

#include <algorithm>
#include <cmath>
#include <numeric>

#include "modde/operators.hpp"

namespace modde
{
    namespace
    {
        //! Columns of X whose covariance gives the eigenbasis for BEST and NEAREST_BEST (spec/crossover.md §3).
        Indices eigen_subset(const Parameters &p, const Settings &s)
        {
            const Index n = p.lambda;
            Indices idx;
            const auto subset = s.modules.eigen_crossover_subset;
            const Index k = std::clamp<Index>(
                static_cast<Index>(std::llround(*s.eigen_crossover_subset_size * static_cast<Float>(n))), 2, n);
            if (subset == EigenSubset::BEST)
                idx = p.pop.argsort();
            else // NEAREST_BEST: by Euclidean distance to the best individual (which has distance 0)
            {
                const Vector best = p.pop.X.col(p.pop.best());
                Vector dist(n);
                for (Index i = 0; i < n; ++i)
                    dist(i) = (p.pop.X.col(i) - best).squaredNorm();
                idx.resize(static_cast<size_t>(n));
                std::iota(idx.begin(), idx.end(), Index{0});
                std::stable_sort(idx.begin(), idx.end(), [&](Index a, Index b) { return dist(a) < dist(b); });
            }
            idx.resize(static_cast<size_t>(k));
            return idx;
        }
    } // namespace

    void apply_crossover(Parameters &p, const OperatorScope &scope)
    {
        const auto &s = scope.s;
        const auto &m = s.modules;
        const Index n = p.lambda, d = p.d;

        if (m.crossover == CrossoverType::NONE) // the trial is the donor; nothing is drawn
        {
            p.crossover_was_eigen = p.crossover_was_exp = false;
            if (scope.arm < 0)
            {
                p.U = p.V;
                p.CR_actual.setOnes(n);
                return;
            }
            if (scope.arm == 0)
            {
                p.U.resize(d, n);
                p.CR_actual.resize(n);
            }
            for (Index i = 0; i < n; ++i)
                if (scope.includes(p, i))
                {
                    p.U.col(i) = p.V.col(i);
                    p.CR_actual(i) = 1.0;
                }
            return;
        }

        // Once per generation: eigenbasis or not, then exponential or binomial (spec/crossover.md).
        // A probability of 1 draws nothing, so the default random stream is unchanged.
        bool eigen = m.eigen_crossover && n >= 2;
        if (eigen && *s.eigen_crossover_prob < 1.0)
            eigen = p.rng.uniform() < *s.eigen_crossover_prob;
        bool use_exp = m.crossover == CrossoverType::EXP;
        if (m.crossover == CrossoverType::BIN_EXP)
            use_exp = p.rng.uniform() < *s.crossover_exp_prob;
        p.crossover_was_eigen = eigen;
        p.crossover_was_exp = use_exp;

        // NL-SHADE-RSP: binomial CR 0 in the first half of the budget, then 2t - 1
        const bool ramp = m.crossover == CrossoverType::BIN_EXP && m.crossover_bin_CR == CrossoverBinCR::RAMP;
        const Float ramp_CR = std::max<Float>(0.0, 2.0 * p.progress() - 1.0);

        const Parameters::EigenBasis *basis = nullptr;
        if (eigen)
        {
            const auto subset_type = m.eigen_crossover_subset;
            const Float subset_size = *s.eigen_crossover_subset_size;
            for (const auto &e : p.eigen_bases) // computed already for another arm
                if (e.subset == subset_type && (subset_type == EigenSubset::ALL || e.subset_size == subset_size))
                    basis = &e;
            if (!basis)
            {
                Parameters::EigenBasis e{subset_type, subset_size, {}, {}, {}};
                Matrix subset; // ALL: the population itself, without a copy
                if (subset_type != EigenSubset::ALL)
                {
                    const Indices sel = eigen_subset(p, s);
                    subset.resize(d, static_cast<Index>(sel.size()));
                    for (Index j = 0; j < subset.cols(); ++j)
                        subset.col(j) = p.pop.X.col(sel[static_cast<size_t>(j)]);
                }
                const Matrix &S = subset_type == EigenSubset::ALL ? p.pop.X : subset;
                const Index k = S.cols();
                const Vector mean = S.rowwise().mean();
                const Matrix centred = S.colwise() - mean;
                const Matrix C = centred * centred.transpose() / static_cast<Float>(k - 1);
                Eigen::SelfAdjointEigenSolver<Matrix> solver(C);
                e.B = solver.eigenvectors();
                e.Xb = e.B.transpose() * p.pop.X; // KI-16: B^T x, not B x
                e.Vb = e.B.transpose() * p.V;
                p.eigen_bases.push_back(std::move(e));
                basis = &p.eigen_bases.back();
            }
        }
        const Matrix &Xs = eigen ? basis->Xb : p.pop.X;
        const Matrix &Vs = eigen ? basis->Vb : p.V;

        Matrix Us = Xs;
        if (scope.arm <= 0)
            p.CR_actual.resize(n);
        for (Index i = 0; i < n; ++i)
        {
            if (!scope.includes(p, i))
                continue;
            const Float CR = p.CR_used(i);
            Index taken = 0; // coordinates from the donor (L-SRTDE's actual CR)
            if (!use_exp)
            {
                const Float CR_bin = ramp ? ramp_CR : CR;
                const Index j_rand = p.rng.randint(d);
                for (Index j = 0; j < d; ++j)
                {
                    const Float rho = p.rng.uniform();
                    if (rho <= CR_bin || j == j_rand)
                    {
                        Us(j, i) = Vs(j, i);
                        ++taken;
                    }
                }
            }
            else
            {
                const Index k = p.rng.randint(d);
                const Index L_max = m.crossover_exp_wrap ? d : d - k; // without wrapping: stop at the last coordinate
                Index L = 1;
                while (L < L_max && p.rng.uniform() < CR)
                    ++L;
                for (Index l = 0; l < L; ++l)
                {
                    const Index j = (k + l) % d;
                    Us(j, i) = Vs(j, i);
                }
                taken = L;
            }
            p.CR_actual(i) = static_cast<Float>(taken) / static_cast<Float>(d);
        }
        if (scope.arm < 0)
        {
            if (eigen)
                p.U.noalias() = basis->B * Us;
            else
                p.U = std::move(Us); // no second copy
            return;
        }
        if (scope.arm == 0)
            p.U.resize(d, n);
        for (Index i = 0; i < n; ++i)
            if (scope.includes(p, i))
                p.U.col(i) = eigen ? Vector(basis->B * Us.col(i)) : Vector(Us.col(i));
    }
} // namespace modde
