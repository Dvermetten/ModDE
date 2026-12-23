# Selection, success record and archive

Parameters: `use_archive`, `archive_content`, `archive_rate`.

## 1. One-to-one selection
For each `i` (minimisation):

`x_i ← u'_i` and `f_i ← f(u'_i)` if `f(u'_i) ≤ f_i` (ties go to the trial), otherwise unchanged.

Unevaluated trials (beyond the budget) never win, even against a parent with `f = +∞`; evaluated trials with `f = +∞` (or NaN, treated as +∞) tie with an infinite parent and win (settings.md §2). When all values are equal (a plateau), every trial wins, but `S` is empty, so SHADE memories and the archive are not updated.

## 2. Success record `R`
Fixed at selection time, so later reordering cannot misalign it (KI-7):

| Entry | Contents | Used by |
|---|---|---|
| `S` | `{i : f(u'_i) < f_i}` (strict improvement) | below |
| `S_F, S_CR` | `F̃_i, CR̃_i` for `i ∈ S` | SHADE memories |
| `Δf` | `f_i − f(u'_i) > 0` for `i ∈ S` (old minus new) | SHADE weights |
| replaced parents | old `x_i` for `i ∈ S` | archive |
| `W` | `{i : f(u'_i) ≤ f_i}` (trial selected, ties included) | jDE commit |

## 3. Archive (`use_archive`)
- Starts empty (KI-26).
- In `adapt()`: insert `|S|` vectors, depending on `archive_content` (D-D15):
  - `PARENTS` (default): the replaced parents `x_i`, `i ∈ S` (JADE, SHADE, L-SHADE papers).
  - `TRIALS`: the successful (bound-corrected) trial vectors `u'_i`, `i ∈ S`. This is what Tanabe's L-SHADE code does, and what produced the published CEC2014 L-SHADE results (KI-48).
- **Capacity** `c = round(archive_rate · λ)`, with `λ` the current population size (D-D4). Whenever `|A| > c` (after insertion, or after `λ` shrinks under population reduction), remove members chosen uniformly at random until `|A| = c`.
- Only vectors are stored (no fitness is needed).
- `archive_rate` replaces 0.0.4's `archive_size`, which was always overwritten with `2·λ` (KI-30).

## 4. Archive probability `p_A` (`archive_selection = ADAPTIVE`, Phase 6, M6.6)
NL-SHADE-RSP code (`nl_shade_rsp.cpp:528-558`). After selection, over the trials that used the
adaptive rule (mutation.md §4; `n_A` of them in total, all trials without an ensemble):
- for every *selected* trial (`f(u'_i) ≤ f_i`, ties included) the relative improvement
  `g_i = (f_i − f(u'_i)) / |f_i|` (the code divides by `f_i`, which is the same for `f > 0`, the
  CEC case; a non-finite `g_i`, e.g. for `f_i = 0`, counts as 0);
- `G_A` = sum of `g_i` over the selected trials whose `x̃_r2` came from the archive, `m` their
  number; `G_P` = the sum over the other selected trials.
- If `m > 0`: `Ḡ_A = G_A / m`, `Ḡ_P = G_P / (n_A − m)` (as in the code: `m` counts only the
  *selected* archive trials, and the other mean divides by all remaining trials, selected or not;
  0 if `n_A = m`), and `p_A = 0.5` if `Ḡ_A = 0`, else `p_A = clip(Ḡ_A / (Ḡ_A + Ḡ_P), 0.1, 0.9)`.
- If `m = 0`: `p_A = 0.5`.

`p_A` starts at 0.5 and is reset to 0.5 by a restart. One `p_A` serves the run (with an ensemble:
all arms that use `ADAPTIVE`).

*Deviation:* the code shrinks the archive with the population by dropping its last members
(`CurrentArchiveSize = ArchiveSize`); modde removes random members (§3), as for every archive. Its
capacity is `⌊round(λ)·2.1⌋` with a floor of 4 (modde: `round(2.1·λ)`).

## Random draws
Selection: none. Archive: the members removed when over capacity.
