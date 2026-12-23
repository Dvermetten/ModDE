# F / CR control

Parameters: `F0`, `CR0`, `adaptation_method_F`, `adaptation_method_CR`,
`memory_size`, `shade_scale_F`, `shade_scale_CR`, `shade_F_redraw`,
`memory_weights`, `memory_learning_rate`, `memory_fixed_slot`, `memory_CR_record`,
`memory_terminal_CR`, `jde_tau_F`, `jde_F_lower`, `jde_F_width`, `jde_tau_CR`,
`parameter_caps` (1.0: `use_jso_caps`, a deprecated alias of `parameter_caps="JSO"`).

F and CR are controlled **independently**: any F method can be combined with
any CR method (e.g. SHADE F + jDE CR). Each individual stores `F_i, CR_i`
(initially `F0, CR0`). Every generation:
- **step 0** samples the values used in that generation, `F̃_i, CR̃_i`;
- **`adapt()`** (step 7) updates memories and stored values from the success record `R` (selection_archive.md).

## 1. NONE
`F̃_i = F_i = F0`, `CR̃_i = CR_i = CR0`. No update.

## 1a. Success rate (`adaptation_method_F = SUCCESS_RATE`, Phase 6, M6.3; L-SRTDE code)
The **success rate** `SR` is the share of trials selected in the last generation, ties included
(`|W| / λ`, with `λ` the size of that generation before any reduction); `SR = 0.5` before the
first generation and after a restart (L-SRTDE). It is available as `stats.success_rate` and also
drives `pbest_sampling = SUCCESS_RATE` (mutation.md §3).

**Step 0:** `F̃_i ~ N(0.4 + 0.25·tanh(5·SR), 0.02)`, redrawn until `0 ≤ F̃_i ≤ 1`. The constants
are L-SRTDE's (fixed, not settings). `F0` and the stored `F_i` are not used. No update in `adapt()`.

## 2. SHADE family (memories)
Memories `M_F[0…H−1]` and `M_CR[0…H−1]`, with `H = memory_size`, initialised to
`F0` / `CR0` (spec README open point 3). There is one write index `k` (initially 0),
**shared** by both memories.

**Step 0 (sampling):** per individual, draw one slot `r_i ~ U{0…H'−1}`, used for both F and CR,
with `H' = H + 1` for `memory_fixed_slot = EXTRA` and `H' = H` otherwise.
The *location* of slot `r` is `μ_F(r) = M_F[r]`, `μ_CR(r) = M_CR[r]`, except for a **fixed slot**
(`memory_fixed_slot`, Phase 6), whose location is `μ_F = μ_CR = 0.9`:
- `LAST` (iL-SHADE/jSO code): the last slot `r = H−1`, whatever is stored there. With `H = 1` the
  only slot is fixed, so nothing is adapted (resolution warns).
- `EXTRA` (LSHADE-RSP code, M6.3): an additional slot `r = H` with no stored value; the `H` real
  slots all adapt.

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
2. **Recorded CR** (`memory_CR_record`, M6.3): `S_CR` holds the sampled `CR̃_j` (`SAMPLED`,
   default) or the `ACTUAL` fraction of coordinates trial `j` took from its donor (L-SRTDE code;
   at least `1/d` for binomial crossover, `L/d` for exponential; counted in the eigenbasis with
   eigenvector crossover). With `ACTUAL`, `max(S_CR) > 0`, so an `LSHADE` CR memory never becomes
   terminal.
3. **New values:**
   - `L_F = Σ w·S_F² / Σ w·S_F` (**weighted Lehmer mean**, KI-20; for both SHADE and SHADE_MODIFIED);
   - `L_CR`: `SHADE`: `Σ w·S_CR` (weighted arithmetic mean); `LSHADE`: terminal if `max(S_CR) = 0`
     (see 5.), otherwise `Σ w·S_CR² / Σ w·S_CR` (Lehmer mean). This is L-SHADE's rule (D-D10).
   - **Recorded F** (Phase 6, M6.6): by default each success's own `F̃_j`. With
     `memory_code_rules = NL_SHADE_RSP` and `adaptation_method_F = SHADE` (not SHADE_MODIFIED,
     which draws no slot-wise F), the NL-SHADE-RSP code (KI-54 (5)): every success records the
     same value, the *untruncated* F drawn last in the generation (the last individual's draw
     before `min(·, 1)`), so `L_F` is that value (0.5 if it is at most `1e-6`, the code's guard).
4. **Smoothing** with `c = memory_learning_rate ∈ (0, 1]` (default 1, i.e. replace):
   `M_F[k] ← (1−c)·M_F[k] + c·L_F`, and likewise for `M_CR[k]`. JADE: `c = 0.1` with `H = 1`;
   jSO and iL-SHADE: `c = 0.5` (`(L + old)/2` in their code).
5. **Terminal CR value** (`LSHADE`, `memory_terminal_CR`):
   - `STICKY` (default; the L-SHADE paper): if `M_CR[k] = ⊥` or `max(S_CR) = 0`, then
     `M_CR[k] ← ⊥` (no smoothing); a terminal slot stays terminal. The LSHADE-RSP code works
     this way (it stores −1 without smoothing and keeps it), unlike the jSO code it builds on.
   - `NUMERIC` (the codes of L-SHADE, iL-SHADE and jSO, KI-48, KI-50): the terminal value is the
     number `L_CR = −1`, which is smoothed like any other value (with `c = 0.5` the slot becomes
     `(old − 1)/2`). A negative slot samples `CR̃ = 0`; the next update can make it positive again.
   - `memory_code_rules = NL_SHADE_RSP` (NL-SHADE-RSP code, M6.6) replaces both: no terminal
     value. `L_CR = Σ w·S_CR² / Σ w·S_CR` if `Σ w·S_CR > 1e-6`, else 0.5 (the code's
     `MeanWL_general`).
6. `k ← (k + 1) mod H`. With `memory_fixed_slot = LAST` the index still cycles over all `H` slots, so
   the last slot is written but never read (as in the iL-SHADE and jSO code); with `EXTRA` it
   cycles over the `H` real slots (LSHADE-RSP code).

If `S = ∅`, the memories and `k` are unchanged (default). With
`memory_code_rules = NL_SHADE_RSP` (NL-SHADE-RSP code, M6.6) the slot `k` is set to `M_F[k] = M_CR[k] =
0.5` without advancing `k`. With an ensemble whose arms have their own memories, an arm without
successes applies the rule to its own memory. A memory exists only if its parameter uses a SHADE-family method, but `k` advances whenever either memory is updated.

## 3. jDE (KI-2, KI-22)
**Step 0:** independently per individual:
- F: with probability `jde_tau_F`, `F̃_i = jde_F_lower + U(0,1)·jde_F_width`; otherwise `F̃_i = F_i`.
- CR: with probability `jde_tau_CR`, `CR̃_i ~ U(0, 1)`; otherwise `CR̃_i = CR_i`.

**Commit, at selection (step 5), before anything can reorder the population:**
for `i ∈ W` (trial selected), `F_i ← F̃_i` and `CR_i ← CR̃_i`. The others keep
their stored values. *(Phase 2: moved from `adapt()` to selection, because an
oppositional jump between selection and `adapt()` reorders individuals.)*

## 4. Caps by budget progress (`parameter_caps`)
Applied **after** step-0 sampling, using the progress `t` at the start of the generation:
- **`JSO`** (KI-21):
  `CR̃_i ← max(CR̃_i, 0.7)` if `t < 0.25`, else `CR̃_i ← max(CR̃_i, 0.6)` if `t < 0.5`;
  `F̃_i ← min(F̃_i, 0.7)` if `t < 0.6`.
- **`ILSHADE`** (Phase 6; iL-SHADE's CEC 2016 code):
  `CR̃_i ← max(CR̃_i, 0.5)` if `t < 0.25`, else `CR̃_i ← max(CR̃_i, 0.25)` if `t < 0.5`;
  `F̃_i ← min(F̃_i, 0.7)` if `t < 0.25`, else `min(F̃_i, 0.8)` if `t < 0.5`, else `min(F̃_i, 0.9)` if `t < 0.75`.

The caps change only the values *used*. What enters `S_F`/`S_CR` (and jDE's
commit) is the used, capped value. The thresholds are fixed constants (README open point 2).

## 4a. Crossover-rate sorting (`CR_sorting`, Phase 6, M6.4)
Only with a SHADE-family CR (`SHADE`, `LSHADE`); after step-0 sampling and §4's caps. The `λ` values
`CR̃_i` of the generation are sorted ascending and reassigned by fitness rank: with the population
sorted by `f` (ascending, ties by index), the individual of rank `k` gets the `k`-th smallest
value. The best individual gets the smallest CR, the worst the largest (NL-SHADE-RSP and
NL-SHADE-LBC code; Stanovov et al. 2023). The memory learns the reassigned value (as in the code).
Sorting after the caps gives the same values as sorting before, since the caps are monotone.
With jDE CR the stored per-individual values would be scrambled, so the option is inactive there.

## 5. Interaction with population size changes
When individuals are removed (population_size.md) or reordered (oppositional
generation), their stored `F_i, CR_i` move with them. The memories are not affected.

## Random draws
Success-rate F: one or more normal draws per individual. SHADE: `r_i`, one normal (none for a terminal CR slot) and one or more Cauchy draws per individual (with `NEW_SLOT`, each redraw of F also draws a new slot). jDE: per adapted parameter and individual one uniform, plus a second one only if the first is below τ.
