# F / CR control

Parameters: `F0`, `CR0`, `adaptation_method_F`, `adaptation_method_CR`,
`memory_size`, `shade_scale_F`, `shade_scale_CR`, `shade_F_redraw`,
`memory_weights`, `memory_learning_rate`, `memory_fixed_slot`,
`memory_terminal_CR`, `jde_tau_F`, `jde_F_lower`, `jde_F_width`, `jde_tau_CR`,
`use_jso_caps`, `use_ilshade_caps`.

F and CR are controlled **independently**: any F method can be combined with
any CR method (e.g. SHADE F + jDE CR). Each individual stores `F_i, CR_i`
(initially `F0, CR0`). Every generation:
- **step 0** samples the values used in that generation, `F̃_i, CR̃_i`;
- **`adapt()`** (step 7) updates memories and stored values from the success record `R` (selection_archive.md).

## 1. NONE
`F̃_i = F_i = F0`, `CR̃_i = CR_i = CR0`. No update.

## 2. SHADE family (memories)
Memories `M_F[0…H−1]` and `M_CR[0…H−1]`, with `H = memory_size`, initialised to
`F0` / `CR0` (spec README open point 3). There is one write index `k` (initially 0),
**shared** by both memories.

**Step 0 (sampling):** per individual, draw one slot `r_i ~ U{0…H−1}`, used for both F and CR.
The *location* of slot `r` is `μ_F(r) = M_F[r]`, `μ_CR(r) = M_CR[r]`, except:
- **Fixed slot** (`memory_fixed_slot`, Phase 6, iL-SHADE/jSO code): the last slot `r = H−1` has
  location `μ_F = μ_CR = 0.9`, whatever is stored there. With `H = 1` the only slot is fixed, so
  nothing is adapted (resolution warns).

Then:
- **CR** (`SHADE` or `LSHADE`): if `μ_CR(r_i)` is terminal (LSHADE only: `⊥` with
  `memory_terminal_CR = STICKY`, a negative value with `NUMERIC`), `CR̃_i = 0`.
  Otherwise `CR̃_i = clip(N(μ_CR(r_i), shade_scale_CR), 0, 1)`.
- **F**:
  - `SHADE`: `F̃_i ~ Cauchy(μ_F(r_i), shade_scale_F)`;
  - `SHADE_MODIFIED`: `F̃_i ~ Cauchy(mean(M_F), shade_scale_F)` (the stored values; the fixed slot does not apply).

  If `F̃_i ≤ 0`, redraw it. `SHADE` with `shade_F_redraw = NEW_SLOT` (default; the SHADE
  paper's text): each redraw first draws a new slot for F only. `SAME_SLOT` (the original codes
  of L-SHADE, iL-SHADE and jSO, KI-50): redraw from the same location. `SHADE_MODIFIED`
  redraws from the same distribution. Then `F̃_i ← min(F̃_i, 1)`.

**`adapt()` (memory update):** if `S ≠ ∅`:
1. **Weights** `w_j`, normalised to sum 1 (`memory_weights`):
   - `IMPROVEMENT` (default; SHADE): `w_j ∝ Δf_j`. An improvement of a parent with `f = +∞`
     has `Δf = +∞`; such improvements get weight 0 (if all gains are infinite, all get equal
     weight), so the memories never become NaN;
   - `DISTANCE` (DISH): `w_j ∝ ‖u'_j − x_j‖₂`, the Euclidean distance between the
     (bound-corrected) successful trial and the parent it replaced;
   - `EQUAL` (JADE): `w_j = 1/|S|`, i.e. unweighted means.
2. **New values:**
   - `L_F = Σ w·S_F² / Σ w·S_F` (**weighted Lehmer mean**, KI-20; for both SHADE and SHADE_MODIFIED);
   - `L_CR`: `SHADE`: `Σ w·S_CR` (weighted arithmetic mean); `LSHADE`: terminal if `max(S_CR) = 0`
     (see 4.), otherwise `Σ w·S_CR² / Σ w·S_CR` (Lehmer mean). This is L-SHADE's rule (D-D10).
3. **Smoothing** with `c = memory_learning_rate ∈ (0, 1]` (default 1, i.e. replace):
   `M_F[k] ← (1−c)·M_F[k] + c·L_F`, and likewise for `M_CR[k]`. JADE: `c = 0.1` with `H = 1`;
   jSO and iL-SHADE: `c = 0.5` (`(L + old)/2` in their code).
4. **Terminal CR value** (`LSHADE`, `memory_terminal_CR`):
   - `STICKY` (default; the L-SHADE paper): if `M_CR[k] = ⊥` or `max(S_CR) = 0`, then
     `M_CR[k] ← ⊥` (no smoothing); a terminal slot stays terminal.
   - `NUMERIC` (the codes of L-SHADE, iL-SHADE and jSO, KI-48, KI-50): the terminal value is the
     number `L_CR = −1`, which is smoothed like any other value (with `c = 0.5` the slot becomes
     `(old − 1)/2`). A negative slot samples `CR̃ = 0`; the next update can make it positive again.
5. `k ← (k + 1) mod H`. With `memory_fixed_slot` the index still cycles over all `H` slots, so
   the last slot is written but never read (as in the iL-SHADE and jSO code).

If `S = ∅`, the memories and `k` are unchanged. A memory exists only if its parameter uses a SHADE-family method, but `k` advances whenever either memory is updated.

## 3. jDE (KI-2, KI-22)
**Step 0:** independently per individual:
- F: with probability `jde_tau_F`, `F̃_i = jde_F_lower + U(0,1)·jde_F_width`; otherwise `F̃_i = F_i`.
- CR: with probability `jde_tau_CR`, `CR̃_i ~ U(0, 1)`; otherwise `CR̃_i = CR_i`.

**Commit, at selection (step 5), before anything can reorder the population:**
for `i ∈ W` (trial selected), `F_i ← F̃_i` and `CR_i ← CR̃_i`. The others keep
their stored values. *(Phase 2: moved from `adapt()` to selection, because an
oppositional jump between selection and `adapt()` reorders individuals.)*

## 4. Caps by budget progress (`use_jso_caps`, `use_ilshade_caps`)
Applied **after** step-0 sampling, using the progress `t` at the start of the generation:
- **jSO** (`use_jso_caps`, KI-21):
  `CR̃_i ← max(CR̃_i, 0.7)` if `t < 0.25`, else `CR̃_i ← max(CR̃_i, 0.6)` if `t < 0.5`;
  `F̃_i ← min(F̃_i, 0.7)` if `t < 0.6`.
- **iL-SHADE** (`use_ilshade_caps`, Phase 6; iL-SHADE's CEC 2016 code):
  `CR̃_i ← max(CR̃_i, 0.5)` if `t < 0.25`, else `CR̃_i ← max(CR̃_i, 0.25)` if `t < 0.5`;
  `F̃_i ← min(F̃_i, 0.7)` if `t < 0.25`, else `min(F̃_i, 0.8)` if `t < 0.5`, else `min(F̃_i, 0.9)` if `t < 0.75`.
  Active only when `use_jso_caps` is off; setting both is an error.

The caps change only the values *used*. What enters `S_F`/`S_CR` (and jDE's
commit) is the used, capped value. The thresholds are fixed constants (README open point 2).

## 5. Interaction with population size changes
When individuals are removed (population_size.md) or reordered (oppositional
generation), their stored `F_i, CR_i` move with them. The memories are not affected.

## Random draws
SHADE: `r_i`, one normal (none for a terminal CR slot) and one or more Cauchy draws per individual (with `NEW_SLOT`, each redraw of F also draws a new slot). jDE: per adapted parameter and individual one uniform, plus a second one only if the first is below τ.
