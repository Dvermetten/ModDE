# Mutation

Parameters: `mutation_base`, `mutation_reference`, `mutation_n_comps`,
`pbest_sampling`, `pbest_rate`, `pbest_rate_max`, `pbest_rate_end`, `pbest_sr_rate`,
`pbest_sr_decay`, `pbest_exclude_target`, `pbest_exclude_until`, `donor_selection`,
`donor_selection_roles`, `donor_selection_pressure`, `mutation_use_weighted_F`, `mutation_reference_scale`,
`mutation_ordered_donors`, `use_archive`, `archive_selection` (archive maintenance:
selection_archive.md).

## 1. Donor vector

For each target `i = 1…λ`, with `n = mutation_n_comps`:

```
v_i = b_i  +  F_ref,i · (x_ref,i − x_i)          (only if mutation_reference ≠ NONE)
           +  F̃_i · (x_r1 − x̃_r2)                (first difference term; x̃ from P ∪ A if use_archive)
           +  Σ_{k=2..n} F̃_i · (x_r(2k−1) − x_r(2k))
```

- **Base vector `b_i`** (`mutation_base`):
  - `RAND`: `x_r0`;
  - `BEST`: `x_best` (lowest `f`; ties broken by lowest index);
  - `TARGET`: `x_i`.
- **Reference term** (`mutation_reference`): `x_ref,i` is
  - `RAND`: `x_r`;
  - `BEST`: `x_best`;
  - `PBEST`: a p-best vector (§3).
- **Difference terms:** `n ≥ 0` terms. With `n = 0` there are none (then `use_archive` has no effect; resolution warns). **Each term uses its own pair of parents** (KI-1 fixed).
- **Archive term** (`use_archive`, KI-27): only the *first* difference term changes. Its second vector `x̃_r2` is drawn uniformly from `P ∪ A` (§4). The number of difference terms is still `n` (as in JADE's current-to-pbest/1 with archive).

## 2. Parents (D-D8, KI-23)

All population members drawn as parents (`r0` for a RAND base, `r` for a RAND
reference, `r1`, and `r2 … r2n` when taken from `P`) are **mutually distinct
and distinct from `i`**. They are drawn uniformly without replacement from
`{1…λ} \ {i}`. Resolution guarantees `λ ≥ n_parents_needed + 1` (settings.md),
also after population reduction (`lambda_min`).

`x_best` and the p-best vector are *not* required to be distinct from `i` or the parents
(with `donor_selection = UNIFORM`; for rank-based selection see §4a).

## 3. p-best (`mutation_reference = PBEST`)

1. Sort the population by `f` (ascending; ties broken by index).
2. Choose `p_i`:
   - `FIXED`: `p_i = pbest_rate` (KI-25);
   - `RANDOM`: `p_i ~ U(2/λ, max(2/λ, pbest_rate_max))`, drawn per individual (SHADE);
   - `LINEAR` (Phase 6; jSO, iL-SHADE): `p = pbest_rate + (pbest_rate_end − pbest_rate)·t`, with
     `t` the progress at the start of the generation. `pbest_rate_end` defaults to
     `pbest_rate / 2` (DERIVED), the factor of jSO and iL-SHADE (`p_max · (1 − 0.5·t)`); an end
     value above `pbest_rate` gives an increasing schedule (LSHADE-RSP).
   - `SUCCESS_RATE` (Phase 6, M6.3; L-SRTDE): `p = pbest_sr_rate · exp(−pbest_sr_decay · SR)`,
     with `SR` the success rate of the previous generation (adaptation.md §1a); L-SRTDE: 0.7 and 7.
3. `k_i = max(1, round(p_i · λ))`, for `LINEAR` `k = max(2, round(p · λ))` (as in the jSO and
   iL-SHADE code), for `SUCCESS_RATE` `k = max(2, ⌊p · λ⌋)` (L-SRTDE code), all at most `λ`.
   `x_ref,i` is drawn uniformly from the `k_i` best individuals.
4. **`pbest_exclude_target`** (Phase 6; iL-SHADE, jSO): while `t < pbest_exclude_until`
   (default 0.5; NL-SHADE-RSP code: 1, i.e. the whole run, M6.6), redraw the p-best
   individual until it differs from `i`. Not possible when `k_i = 1` and `i` is the best
   individual; then `x_ref,i = x_i` (the reference term vanishes).

*Deviation from the jSO / iL-SHADE code:* the codes recompute `p` only in generations in which
the population shrinks, modde in every generation. With linear population size reduction the
population shrinks in almost every generation early in the run; later, `round(p·λ)` changes
only when `λ` does, so `k` differs at most for a few generations by one.

## 4a. Rank-based selection of the difference vectors (`donor_selection`, Phase 6, M6.3)

`UNIFORM` (default): §2 and §4. Otherwise the members of every difference vector are drawn one
after the other, in this order, for each target `i`:

1. the RAND base `r0` and the RAND reference `r` (if any): uniformly, as in §2;
2. the reference (best / p-best, §3) is chosen;
3. for each difference term: `r1`, then `r2`.

`r1` (roles `R1`, `BOTH`) and `r2` (roles `R2`, `BOTH`) are drawn **by rank**: with the population
sorted by `f` (ascending, ties by index; rank `k = 0` is the best), rank `k` has weight

- `LINEAR_RANK`: `λ − k` (LSHADE-RSP code: `3·(λ − k)`; the factor cancels);
- `EXP_RANK`: `exp(−donor_selection_pressure · k / λ)` (L-SRTDE: pressure 3; NL-SHADE-RSP: 1).

Members not ranked are drawn uniformly. Every draw is redrawn while it is `i`, a member drawn
before for this donor, or **the reference** — the latter only if enough members remain
(`λ − |excluded| − 1 ≥ 2n` when the reference is chosen), as in the LSHADE-RSP and L-SRTDE code
(`r1, r2 ≠ pbest`). The archive term of the first difference vector:

- `r2` ranked: from `A` with probability `|A| / (|A| + λ)` (uniformly among its members), else by
  rank from `P` (LSHADE-RSP code);
- `r2` not ranked: uniformly from `P ∪ A` with redraws as in §4.

*Deviation from the LSHADE-RSP and L-SRTDE code:* the codes allow `r1` and `r2` to equal the
target; modde keeps the rule of §2 (`≠ i`). The weights are computed once per generation from the
population at its start (as in both codes).

## 4. Archive draw (`use_archive`)

Let `A` be the archive (selection_archive.md). With `archive_selection = UNION` (default), draw
an index uniformly from `P ∪ A`, i.e. `U{0 … λ + |A| − 1}`. If it refers to a population member
that is `i` or one of the other parents of this donor, redraw. Members of `A` are never
rejected. With an empty archive this reduces to drawing from `P`. (With a ranked `x_r2`, §4a:
from `A` with probability `|A|/(|A| + λ)`, else by rank.)

**`archive_selection = ADAPTIVE`** (Phase 6, M6.6; NL-SHADE-RSP code): draw `u ~ U(0, 1)`; if
`u < p_A` and `A` is not empty, `x̃_r2` is a uniformly drawn member of `A`; otherwise it is drawn
from the population like `x_r2` (uniformly among the members not yet used, or by rank, §4a).
Each trial records whether its `x̃_r2` came from the archive. `p_A` starts at 0.5 and is updated
after every selection (selection_archive.md §4).

## 4b. Ordered donors (`mutation_ordered_donors`, Phase 6, M6.6)

EBSHADE's current-to-ord_pbest (mLSHADE-RL code): after the reference member `x_ref` and the
first pair `x_r1, x_r2` are drawn as usual, the three are sorted by `f` (stable, in the order
r1, r2, ref) and reassigned: the best becomes `x_ref`, the median `x_r1`, the worst `x_r2`. The
first difference therefore points from a worse to a better member, and the reference term goes
to the best of the three. With `PBEST` this is current-to-ord_pbest, with `RAND`
current-to-ord_best (three random members), with `BEST` the reference stays `x_best` and only the
pair is ordered. Further difference terms are unchanged. All three come from the population (as
in the code): the first difference term does not use the archive (resolution warns if
`use_archive` is set). Requires a reference and `n ≥ 1` (else no effect; resolution warns). The
recorded parents (`last_parents`) are in the order drawn. In the mLSHADE-RL code the weighted F
(0.7/0.8/1.2) multiplies both terms; in modde `mutation_use_weighted_F` applies to the reference
term only (§5).

## 5. Scale factors

- `F̃_i` is the scale factor of this generation (adaptation.md).
- **Weighted F** (`mutation_use_weighted_F`, KI-24): **only the reference term** uses
  `F_ref,i = w(t)·F̃_i`, where `w(t) = 0.7` if `t < 0.2`, `0.8` if `t < 0.4`, else `1.2`
  (jSO; fixed constants, README open point 2). Without weighted F, `F_ref,i = F̃_i`.
  With `mutation_reference = NONE` the module has no effect (resolution warns).
- `t` is the progress at the start of the generation.
- **Reference scale** (`mutation_reference_scale`, Phase 6, M6.6): `F` (above); `UNIFORM`:
  `F_ref,i = K_i ~ U(0, 1)`, one per individual (CoDE and MPEDE code); `UNIFORM_PER_COORDINATE`:
  `K_ij ~ U(0, 1)` per coordinate (EPSDE code, `rand(1, D)`). Weighted F has no effect then
  (resolution warns). DE/current-to-rand/1 is `mutation_base = TARGET`, `mutation_reference =
  RAND`, `mutation_reference_scale = UNIFORM`, `crossover = NONE` (crossover.md §0): `u_i = x_i +
  K_i(x_r − x_i) + F_i(x_r1 − x_r2)`. *Deviation:* in the CoDE / MPEDE code the three members may
  coincide with each other and with the target (`floor(rand·NP) + 1`); modde keeps them distinct
  (§2).

## Random draws
Per individual: the distinct parents; for `PBEST`, `p_i` (if `RANDOM`) and the
index among the top `k_i` (plus redraws with `pbest_exclude_target`); for the archive term, one
index plus redraws. With rank-based selection (§4a) the parents are drawn one at a time (one
uniform number per draw and redraw; one more for the archive decision when `r2` is ranked), so
the random stream differs from the `UNIFORM` path even for uniformly drawn members. With
`archive_selection = ADAPTIVE`: one uniform number for the archive decision, then one index (or
draws with redraws from the population). With a `UNIFORM` reference scale: one number per
individual, with `UNIFORM_PER_COORDINATE` `d` numbers, after the reference member is drawn.
