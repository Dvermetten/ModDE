# modde development notes

Working space for developers, not user documentation (that is in `docs/`).
modde 1.0 was planned and built in Phases 0–5; those plans are archived in
[archive/](archive/README_1.0_plan.md). Current work is Phase 6:
[04_scope_extension.md](04_scope_extension.md).

## Documents

| Document | Contents |
|---|---|
| [04_scope_extension.md](04_scope_extension.md) | Phase 6 plan: cleanup after 1.0 and the new modules, with milestones |
| [spec/](spec/README.md) | Module spec: exact math and every random draw, per module category. The reference for the C++ code and the tests |
| [DECISIONS.md](DECISIONS.md) | Design decisions with options, recommendation and status, plus a dated log |
| [FEATURE_REQUESTS.md](FEATURE_REQUESTS.md) | Backlog of deferred features (FR-n) |
| [KNOWN_ISSUES.md](KNOWN_ISSUES.md) | Differences between reference code and papers found during validation (KI-48 and later) |
| [validation_results.md](validation_results.md) | Results of the validation campaign (logging, interactions, reference variants, CEC) |
| [benchmarks.md](benchmarks.md) | Speed measurements from `benchmarks/benchmark.py`; the baseline for CPU-time checks |
| [archive/](archive/) | Finished 1.0 plans: C++ backend, documentation, module validation, the 0.0.4 code audit (KI-1 to KI-47) and the phase checklist |
| `studies/` | Experiments, raw data and reports. **Local only, not in the repository** (see `.gitignore`) |

## How a module is added

spec → registry → C++ → tests → interaction study → docs, as in the
contributor guide (`docs/contributing.md`). Phase 6 adds two rules
([04_scope_extension.md](04_scope_extension.md) §B1): every module has a null
setting that keeps the current behaviour, and constants come from the authors'
code. Validation uses modde's own tests and reference implementations, or the
authors' original code and published raw results; third-party
reimplementations are not used as references.

## Phase 6 progress

- [x] Literature survey and plan (2026-11-24); decisions recorded in [DECISIONS.md](DECISIONS.md) §F.
- [x] A1: deprecation of `modde.legacy` announced (no removal version yet).
- [x] A2: finished plans archived.
- [x] A4: release bookkeeping: 1.0.0 released 2026-12-02 (tag `v1.0.0`, wheels and sdist on PyPI via trusted publishing, GitHub Pages live).
- [x] M6.0 CPU-time check: `benchmarks/overhead.py`, limits 5 % overall / 10 % per configuration / 25 % per measurement (from A/A noise on the laptop).
- [x] M6.1 Generalised success-history memory; presets `jSO`, `JADE`, `iL-SHADE`, `DISH` (validation: [validation_results.md](validation_results.md) §5).
- [x] M6.2 Non-linear population size reduction and restarts.
- [x] M6.3 Donor selection, p-schedules, success-rate F; presets `LSHADE-RSP`, `L-SRTDE-like` (validation: [validation_results.md](validation_results.md) §6).
- [x] M6.4 Crossover and repair options (D-F9; no repair options, see there).
- [x] M6.5 Operator dispatch and ensembles (D-F5 go; D-F10).
- [x] M6.6 Small operators and NL-SHADE-RSP's rules; preset `NL-SHADE-RSP` (validation: [validation_results.md](validation_results.md) §7; D-F11, BDVS deferred).
- [x] Priors for the configuration space (D-F7): weights from the prior study v1 (2026-12-22), measured on the 1.0.0 space; options added in Phase 6 keep weight 1 until the study is rerun on the Phase 6 space.
- [ ] Re-evaluate [FEATURE_REQUESTS.md](FEATURE_REQUESTS.md).

## Conventions
- Decisions are referenced as `D-<area><n>` (e.g. `D-A1`). Status values: `OPEN`, `PROPOSED`, `DECIDED (date)`.
- Known issues are `KI-<n>`, feature requests `FR-<n>`.
- When a decision is made, update its status in [DECISIONS.md](DECISIONS.md) and the affected plan document in the same commit.
