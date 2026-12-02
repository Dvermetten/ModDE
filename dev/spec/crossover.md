# Crossover

Parameters: `crossover`, `crossover_exp_prob`, `crossover_bin_CR`, `crossover_exp_wrap`,
`eigenvalue_crossover`, `eigen_crossover_prob`, `eigen_crossover_subset`,
`eigen_crossover_subset_size`. Uses `CR̃_i` (adaptation.md).

## 0. Per generation (Phase 6, M6.4)
Before the individuals are crossed, in this order:
1. **Eigenbasis or not** (`eigenvalue_crossover`): with `eigen_crossover_prob < 1`, one `ρ ~ U(0,1)`;
   the whole generation uses the eigenbasis (§3) if `ρ < eigen_crossover_prob`, else the
   coordinate basis. With probability 1 nothing is drawn (the random stream of 1.0 is unchanged).
2. **Crossover type** (`crossover = BIN_EXP`): one `ρ ~ U(0,1)`; the whole generation uses EXP if
   `ρ < crossover_exp_prob`, else BIN. `BIN` and `EXP` draw nothing.

Both decisions are per generation, not per individual, as in the authors' codes (LSHADE-cnEpSin:
`if rand < pb` once per generation; NL-SHADE-RSP: `CrossExponential` once per generation, KI-54).

**`crossover = NONE`** (Phase 6, M6.6; the current-to-rand/1 strategy in the CoDE, MPEDE and EPSDE
code): the trial is the donor, `u_i = v_i`; nothing is drawn (also not the eigenbasis decision;
`eigenvalue_crossover` has no effect, resolution warns) and the actual CR is 1. `CR̃_i` is still
sampled and recorded if a CR control is set (resolution warns that it does not affect the trials).

## 1. Binomial (`BIN`)
For each `i`: draw `j_rand ~ U{1…d}`. For each coordinate `j`, draw `ρ_ij ~ U(0,1)`, and set

`u_ij = v_ij` if `ρ_ij ≤ CR̃_i` or `j = j_rand`, otherwise `x_ij`.

At least one coordinate always comes from the donor.

**Binomial CR under `BIN_EXP`** (`crossover_bin_CR`): `ADAPTED` (default) uses `CR̃_i`; `RAMP`
(NL-SHADE-RSP code) uses `CR_b = max(0, 2t − 1)` for every individual, with `t` the progress at
the start of the generation: 0 (only `j_rand`) in the first half of the budget, then rising
linearly to 1. `CR̃_i` is still what the memory learns (`memory_CR_record = SAMPLED`), as in the
code. *Deviation:* the code computes the ramp from the evaluation count before each trial, modde
once per generation.

## 2. Exponential (`EXP`)
For each `i`:
1. Draw a start `k ~ U{1…d}` and set `L = 1`.
2. While `L < d`: draw `ρ ~ U(0,1)`; if `ρ < CR̃_i` then `L ← L + 1`, else stop.
3. `u_ij = v_ij` for the `L` cyclically consecutive coordinates `k, k+1, …, k+L−1 (mod d)`; otherwise `u_ij = x_ij`.

`L` follows a truncated geometric distribution: `P(L ≥ l) = CR̃^(l−1)`.

**Without wrapping** (`crossover_exp_wrap = False`, NL-SHADE-RSP code): step 2 runs while
`L < d − k` (0-based `k`), so the block `k … k+L−1` never passes the last coordinate. Blocks that
start late are short: coordinate `d` is taken more often than coordinate 1.

## 3. Eigenvector crossover (`eigenvalue_crossover`)
In a generation that uses the eigenbasis (§0), before crossover:
1. Compute the covariance of a subset `S` of the current population, `C = cov(X_S)` (`d × d`, normalised by `|S| − 1`), and its eigendecomposition `C = B Λ Bᵀ` (`B` orthonormal, columns are eigenvectors). `S` (`eigen_crossover_subset`, Phase 6, M6.4):
   - `ALL` (default): the whole population;
   - `BEST` (CoBiDE): the `k` best individuals by `f` (ties by index);
   - `NEAREST_BEST` (LSHADE-cnEpSin code): the `k` individuals nearest to the best one in Euclidean distance (the best included; ties by index);

   with `k = min(λ, max(2, round(eigen_crossover_subset_size · λ)))` (cnEpSin: `round(0.5·NP)`).
2. Express target and donor in the eigenbasis: `x'_i = Bᵀ x_i`, `v'_i = Bᵀ v_i`. **KI-16 fixed:** 0.0.4 used `B x`, a rotation into a different basis.
3. Apply BIN or EXP to `x'_i, v'_i`, giving `u'_i`.
4. Rotate back: `u_i = B u'_i`.

Notes:
- The eigenvectors are ordered by ascending eigenvalue (Eigen's `SelfAdjointEigenSolver`); their signs are not normalised. The order decides which coordinates are "consecutive" for `EXP`. With equal eigenvalues the basis is not unique, so results depend on the solver.
- With `λ < 2` the covariance is undefined and the rotation is skipped (plain crossover).
- With `λ ≤ d`, `C` is singular. The eigendecomposition still exists, and the zero-eigenvalue directions are an arbitrary orthonormal completion. This is acceptable, but noted for the interaction study.
- README open point 4 (resolved in M6.4): CoBiDE and LSHADE-cnEpSin apply it with probability 0.4 per generation, on half of the population; `eigen_crossover_prob` and `eigen_crossover_subset` cover both. Guo & Yang's own setting could not be verified.
- *Not reproduced from the cnEpSin code:* it adds `(λ_max/10²⁰ − λ_min)·I` to `C` when its condition number exceeds 10²⁰. Adding a multiple of `I` does not change the eigenvectors, so this only matters for rounding.

## Random draws
- BIN: `d` uniforms and one `j_rand` per individual.
- EXP: one start index plus up to `d − 1` uniforms per individual.
- Eigen: none extra, apart from §0 (one uniform per generation if `eigen_crossover_prob < 1`).
- `BIN_EXP`: one uniform per generation (§0).
