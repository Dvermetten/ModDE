# Decision Register

Every open design decision for the next version, grouped by where it comes
from. Each entry lists the options, a recommendation and a status.

- 🔴 **Blocking**: must be decided in Phase 0, before code is written.
- 🟠 **Before the relevant phase**.
- 🟢 **Can be deferred**.

Sources inspected: modcma 1.2.0 (installed wheel + GitHub `setup.py`,
`pyproject.toml`, `CMakeLists.txt`, `include/*.hpp`, publish workflow),
ioh 0.3.22, ConfigSpace 1.2.2, modde 0.0.4.

## Summary of blocking decisions

| ID | Question | Recommendation |
|----|----------|----------------|
| D-A1 | nanobind or pybind11? | ✅ **DECIDED:** nanobind |
| D-A2 | Build backend | ✅ **DECIDED:** scikit-build-core + CMake |
| D-A3 | Eigen? How to include it? | ✅ **DECIDED:** Eigen as git submodule |
| D-A5 | Fate of the pure-Python implementation and the old API | ✅ **DECIDED:** keep 0.0.4 code as deprecated legacy (`modde.legacy`, proposed); remove once stable |
| D-A6 | Adopt modcma's Modules/Settings/Parameters split? | ✅ **DECIDED:** yes; `lambda0`/`F0`/`CR0`; integer `mutation_n_comps` |
| D-A9 | Population memory layout | ✅ **DECIDED:** `d × n` internally, `n × d` in Python |
| D-A11 | Objective calling convention | ✅ **DECIDED:** batch default + per-individual fallback; add speed test |
| D-A13 | RNG and reproducibility guarantee | ✅ **DECIDED:** same seed → same result on the same platform/version only (documented) |
| D-A18 | Python versions / platforms | ✅ **DECIDED:** Python ≥ 3.10; CI on Windows + Linux, Python 3.11; no `-march=native` |
| D-B1 | Accepted problem types | ✅ **DECIDED:** any callable + dim + bounds; the front end wraps plain callables with ioh by default (amended via D-B3) |
| D-D1 | Parameter-conflict policy | ✅ **DECIDED:** user values never overridden; conflicts raise errors; derived values carry provenance |
| D-D3 | Literature fidelity vs. keep 0.0.4 behaviour | ✅ **DECIDED:** bugs (KI-1…15) are fixed; paper deviations (KI-20…28) move to the paper version, each with a before/after impact report |

---

## A. Framework architecture (modcma as template)

### D-A1 🔴 Binding library: nanobind vs. pybind11
- **Context:** modcma's C++ backend uses **pybind11**, not nanobind (confirmed in the compiled `.pyd` and `setup.py`). Choosing nanobind means following modcma's *structure* while rewriting the binding layer from scratch.
- **Options:** (a) nanobind; (b) pybind11 (copy-paste friendly with modcma).
- **nanobind pros:** smaller binaries, lower call overhead, faster compiles, **stable-ABI (abi3) wheels for Python ≥ 3.12**, built-in stub generation (`nanobind.stubgen` / `nanobind_add_stub`), Eigen casters.
- **nanobind cons:** no setuptools helper (CMake required), differences from pybind11 in casters and ownership semantics (stricter about implicit conversions), less code reuse from modcma.
- **Recommendation:** (a) nanobind. The structural reuse from modcma is what matters, and the binding file is small.
- **Status:** DECIDED (2026-11-19): nanobind. modcma is inspiration, not a template: its decisions are not adopted by default, each is weighed on its own merits.

### D-A2 🔴 Build system
- **Options:** (a) scikit-build-core + CMake (nanobind's recommended path); (b) setuptools calling CMake; (c) meson-python.
- **Recommendation:** (a). The same `CMakeLists.txt` also builds the C++-only targets (benchmark driver, optional C++ tests), which modcma keeps in a separate CMake file.
- **Status:** DECIDED (2026-11-19): scikit-build-core + CMake.

### D-A3 🔴 Linear algebra library and how it is included
- **Context:** modcma vendors Eigen in `external/`. Eigen is needed for eigenvector crossover (covariance + `SelfAdjointEigenSolver`) and is handy for population ops.
- **Options:** (a) Eigen vendored (modcma); (b) Eigen as a git submodule; (c) CMake `FetchContent` at build time; (d) no Eigen (own `std::vector` matrices).
- **Recommendation:** Eigen via (b) or (c). Vendoring bloats the repo, and FetchContent needs network access in sdist builds (fine with cibuildwheel; less so for offline installs).
- **Status:** DECIDED (2026-11-19): Eigen as a **git submodule** (b). No strong reason for FetchContent: a submodule works offline, pins an exact Eigen commit, and its sources end up in the sdist. Contributors need `git clone --recursive` (document in the developer guide).

### D-A4 🟠 C++ standard
- **Options:** C++17 (modcma, max compatibility) or C++20 (concepts, `std::span`, designated initialisers).
- **Recommendation:** C++17 unless a compelling C++20 feature appears. nanobind supports both.
- **Status:** DECIDED (2026-11-19): C++17. C++20 adds no feature that would give major speedups for this code; performance comes from Eigen, memory layout and compiler flags. Revisit only if a concrete need appears.

### D-A5 🔴 Package layout and the fate of the pure-Python implementation and the 0.0.4 API
- **Context:** modcma keeps its Python version as a "legacy, not actively developed" implementation next to `modcma.c_maes`. Our 0.0.4 Python code has the bugs listed in archive/KNOWN_ISSUES_0.0.4.md.
- **Options:**
  1. Remove it; the C++ core is the only implementation.
  2. Keep it as `modde.legacy` (frozen, documented as such).
  3. Keep it only as a test oracle.
  4. Keep the old `ModularDE(problem, **kwargs)` signature as a thin compatibility shim over the C++ core, translating old kwargs.
- **Sub-decision (module naming):** a flat `modde._core` with re-exports in `modde`, or a modcma-style subpackage (`modde.c_de`)?
- **Recommendation:** (1) for the package. Write a fresh NumPy reference *from the spec* for tests (WS3 §5.1). A kwargs shim (4) is cheap if the new `ModularDE` keeps accepting `(problem, **settings)`, so decide it together with D-E4. Use a flat `modde._core` with everything re-exported from `modde`.
- **Status:** DECIDED (2026-11-19): keep the current Python implementation as a **legacy** version that emits a `DeprecationWarning`, and remove it once the new package is fully stable. Proposed mechanics (to confirm): the 0.0.4 classes move to `modde.legacy` (`ModularDE`, `AskTellDE`, `Parameters`, `Population`), which warns on import. Top-level `modde.*` names belong to the new C++-backed API. The legacy code is frozen and gets no bug fixes; archive/KNOWN_ISSUES_0.0.4.md documents its behaviour. The C++ extension is `modde._core`, re-exported from `modde`.

### D-A6 🔴 Object model
- **Context:** modcma separates `Modules` (enums/bools) → `Settings(dim, modules, **numerics)` → `Parameters` (runtime state, strategy objects) → `ModularCMAES`. Our 0.0.4 has one `Parameters` class mixing all of this.
- **Options:** (a) adopt modcma's model; (b) single settings object.
- **Recommendation:** (a), plus a `resolve()` step that records provenance (WS3 §2). This keeps the API familiar to modcma users.
- **Sub-decisions:**
  - **Option naming:** modcma uses UPPERCASE enum names (`SATURATE`). 0.0.4 uses lowercase strings (`'saturate'`, `'expc_center'`, `'COTN'`, `'LHC'`, `'jDE'`). Recommend UPPERCASE enums in C++, with case-insensitive string parsing in `settings_from_dict`.
  - **Setting names:** keep 0.0.4 names (`lambda_`, `mutation_base`, …) or align with modcma (`lambda0`, …)? Recommend `lambda0`, `F0`, `CR0` (signals "initial value"). Keep module names descriptive (`mutation_base`, `mutation_reference`, …).
  - **Split modules:** should `mutation_n_comps` stay a module (1, 2) or become an integer setting `n_difference_vectors ≥ 1`?
- **Status:** DECIDED (2026-11-19): (a) Modules/Settings/Parameters split. UPPERCASE enum options with case-insensitive string parsing. Settings `lambda0`, `F0`, `CR0`; descriptive module names kept. `mutation_n_comps` becomes an **integer** setting (≥ 0 allowed in the API, subject to resolution checks). Its validity depends on the population size: λ must cover the parents needed, otherwise resolution raises an error. In the ConfigSpace the default range is {1, 2}. Whether 0 gives working configurations (e.g. current-to-pbest/0, or rand base with no reference = pure crossover with a random individual) is checked in the interaction study (WS3 §5.3).

### D-A7 🟠 Strategy dispatch in C++
- **Options:** (a) virtual base classes + factories returning `shared_ptr` (modcma); (b) `std::variant` + `std::visit`; (c) templates / policy-based design (one type per configuration; very fast but combinatorial compile cost).
- **Recommendation:** (a). The virtual call happens once per generation per operator, not per coordinate, so it costs nothing measurable. It also allows Python-side subclasses (D-A8).
- **Status:** DECIDED (2026-11-19): (a) virtual base classes + factories returning `shared_ptr`.

### D-A8 🟢 User-defined modules in Python
- **Context:** modcma exposes a `PySampler`. nanobind supports Python subclasses of C++ classes via trampolines (`NB_TRAMPOLINE`/`NB_OVERRIDE`).
- **Options:** (a) no Python extensibility; (b) only selected hooks (sampler, bound correction, custom mutation); (c) every strategy overridable.
- **Recommendation:** (b), designed in from the start (base-class signatures must be binding-friendly) but implemented after 1.0 if needed.
- **Status:** DECIDED (2026-11-19): (b) selected Python-overridable hooks (sampler, bound correction, custom mutation), with base-class signatures designed to be binding-friendly from the start. More extensibility after 1.0 if needed (FEATURE_REQUESTS.md).

### D-A9 🔴 Population memory layout
- **Context:** 0.0.4 and modcma store individuals as **columns** (`d × n`). ioh's batch call expects **rows** (`n × d`; verified with ioh 0.3.22). numpy and scikit-learn users expect rows too.
- **Options:** (a) `d × n` column-major internally (Eigen default; each individual contiguous), transposed `n × d` views in Python; (b) `n × d` row-major Eigen internally.
- **Recommendation:** (a) internally. **Expose `n × d` everywhere in the Python API**, which is a breaking change from 0.0.4's `population.x` shape and must be documented.
- **Status:** DECIDED (2026-11-19): (a) column-major `d × n` internally; the Python API exposes `n × d` everywhere. Breaking changes vs 0.0.4 are acceptable when they simplify future development.

### D-A10 🟠 Granularity of the step API
- **Context:** modcma exposes `mutate/select/recombine/adapt`. 0.0.4's `bound_correction()` also evaluates (KI-45).
- **Options:** expose `mutate`, `crossover`, `correct_bounds`, `evaluate`, `select`, `adapt` separately, or only `step`/`run`.
- **Recommendation:** expose all of them. A separate `evaluate` is what makes ask-tell (D-A12) and custom evaluation loops trivial.
- **Status:** DECIDED (2026-11-19): expose `mutate`, `crossover`, `correct_bounds`, `evaluate`, `select`, `adapt`, plus `step`/`run`.

### D-A11 🔴 Objective-function calling convention
- **Context:** modcma calls `Callable[[Vector], float]` once per individual. Each call crosses Python ↔ C++ with GIL acquisition, which dominates runtime for cheap objectives.
- **Options:** (a) per-individual only; (b) batch only (`f(X: n×d) -> n`); (c) batch default, per-individual fallback (flag or auto-detection); (d) both, plus a C++ function-pointer path for C++ objectives.
- **Recommendation:** (c), with an explicit flag (`vectorized=True`) instead of fragile auto-detection. ioh problems are batch-capable. Interacts with D-B4.
- **Status:** DECIDED (2026-11-19): (c) batch evaluation by default with an explicit `vectorized` flag, per-individual fallback. Add a **speed test** comparing batch vs per-individual evaluation to the benchmark suite (D-A19).

### D-A12 🟠 Ask-tell interface
- **Context:** modcma's ask-tell is Python-only. Ours exists in 0.0.4 but is fragile (KI-10/11/15) and per-individual.
- **Options:** (a) drop it; (b) per-individual `ask()`/`tell(x, f)` (0.0.4 semantics), implemented in C++; (c) generation-level `ask() -> X (n×d)` / `tell(X, f)`, built on the split step API; (d) (c) plus a per-individual convenience wrapper in Python.
- **Recommendation:** (d). Match individuals by index, not by float equality of `x` (0.0.4 matches with `==`).
- **Status:** DECIDED (2026-11-19): (d) generation-level `ask() -> X` / `tell(X, f)` on top of the split step API, plus a per-individual convenience wrapper in Python. Individuals are matched by index, not by float equality.

### D-A13 🔴 RNG engine and reproducibility guarantee
- **Options (engine):** `std::mt19937_64`, PCG64 (same as numpy's default), xoshiro256**.
- **Options (guarantee):** (1) same seed → same result on the same platform; (2) the same on **every** platform, which needs our own distribution implementations (the `std::normal_distribution` family is implementation-defined); (3) parity with 0.0.4 (not feasible).
- **Recommendation:** per-instance engine (mt19937_64 or PCG64) and guarantee (2) within a minor version. Results change only in changelog-announced releases.
- **Sub-decision:** how QMC samplers (Sobol/Halton) are scrambled and seeded. modcma has a C++ Sobol (`src/sobol.cpp`) and Halton, MIT licensed and potentially reusable with attribution (D-E6).
- **Status:** DECIDED (2026-11-19): guarantee (1): same seed gives the same result on the same platform and version. No promise across platforms, so `std` distributions may be used. Per-instance engine. **Docs must state this guarantee** (see archive/02_documentation.md, Reproducibility). Bit-reproducibility across platforms is a possible later request (FEATURE_REQUESTS.md).
- **Amendment (2026-11-20):** "same platform" is not enough for bit-identical results. The first CI run of the Windows snapshot (local MSVC 19.39 vs. the CI's newer MSVC) failed. Last-bit differences (compiler version, CPU-dependent C runtime math) break selection ties on plateaus (BBOB f7). The regression test therefore compares with a tolerance (relative 1e-6, at most 6 of 24 functions per case; ulp noise causes at most 4, a real behaviour change at least 20), and the docs state that bit-identical results need the same build on the same machine.

### D-A14 🟠 Initialisation samplers
- **Context:** 0.0.4 offers gaussian, sobol, halton, uniform, LHC (via scipy). The Gaussian sampler can leave the bounds (KI-9).
- **Decisions:** Keep Gaussian (clip, resample or truncate?) or drop it? Implement LHS in C++? Support user-provided initial populations (0.0.4 has `inialize_custom_pop`; note the typo) and `x0`-centred initialisation?
- **Recommendation:** keep all of them; truncate the Gaussian by resampling; keep custom-population support as `Settings.initial_population` (+ optional known fitness).
- **Status:** DECIDED (2026-11-19): keep all samplers (uniform, Gaussian, Sobol, Halton, LHS). Gaussian is truncated by resampling (fixes KI-9). Custom initial population supported via `Settings.initial_population` (+ optional known fitness).

### D-A15 🟢 Floating type
- **Options:** `double` only (modcma: `Float` typedef) or templated.
- **Recommendation:** a `double` typedef, as in modcma.
- **Status:** DECIDED (2026-11-19): `double` via a `Float` typedef.

### D-A16 🟢 Parallel evaluation and threading
- **Options:** none in the core (batch callback lets users parallelise) vs. a built-in thread pool for C++ objectives.
- **Recommendation:** none in the core. Release the GIL around pure C++ work.
- **Status:** DECIDED (2026-11-19): no parallelisation in the core for now. Release the GIL around pure C++ sections (cheap, keeps the door open).

### D-A17 🟢 Restarts and other new modules
- **Context:** modcma has restart strategies (IPOP/BIPOP), repelling restarts, center placement. DE currently has none.
- **Decision:** is v1 a faithful port of the existing module set (+ fixes), or does it add modules (restarts, rand-to-best, current-to-pbest-w as in jSO, non-linear population reduction, …)?
- **Recommendation:** freeze v1 scope to existing modules + fixes. Design `Parameters` so restarts can be added (cf. modcma's `perform_restart`).
- **Status:** DECIDED (2026-11-19): **no new modules in v1**. Extending the set of DE variants covered is a separate later stage: Workstream 4 / Phase 6 "Scope extension" in README.md. `Parameters` should still be designed so that restarts can be added later.

### D-A18 🔴 Supported Python versions, platforms and compiler flags
- **Context:** 0.0.4 CI tests 3.8–3.10. modcma requires ≥ 3.8 and builds Linux wheels with `-march=native`, which can make wheels crash on older CPUs.
- **Recommendation:** Python ≥ 3.9 (or ≥ 3.10; 3.8 is end-of-life); abi3 wheels for ≥ 3.12; Linux x86_64 + aarch64, Windows x64, macOS arm64 (x86_64 optional); **no** `-march=native` in distributed wheels (opt-in CMake flag for local builds).
- **Status:** DECIDED (2026-11-19): Python **≥ 3.10**. CI tests for now on **Windows x64 (windows-latest) and Linux x86_64 (ubuntu-latest), Python 3.11**, matching the main development machine (Windows 11, Python 3.11). Wheels are built for these two platforms first; macOS and aarch64 come later. No `-march=native` / host-specific flags in distributed wheels. abi3 wheels for Python ≥ 3.12 when wheel publishing starts.
- **Amendment (2026-11-23, author):** **macOS wheels before 1.0**: arm64 (macos-14, deployment target 11.0) and x86_64 (macos-15-intel, target 10.15), each built natively. CI tests also on macos-latest. Linux aarch64 stays FR-6.
- **Amendment (2026-12-22):** **Linux aarch64 wheels** (FR-6): built natively on `ubuntu-24.04-arm` (manylinux_2_28, like x86_64); CI tests on it with Python 3.11. CI also tests Python 3.13 and 3.14 on the three main platforms (the cp312 abi3 wheels cover them).

### D-A19 🟠 Performance targets
- **Decision:** what counts as "fast enough"? Proposed metrics: overhead per evaluation (μs) on sphere with batch eval, for d ∈ {10, 100} and λ = 10d; speed-up vs 0.0.4. Proposed target: ≥ 20× speed-up over 0.0.4 for the default configuration at d = 10.
- **Status:** DECIDED (2026-11-19): speed is measured as (1) **overhead per evaluation** (μs, on a trivial objective) and (2) **total wall-clock time to optimise a function X times** (repeated full runs). Target ≈ 20× vs 0.0.4. **Maintainability beats the last few percent**: no added complexity for marginal gains.

### D-A20 🟠 Stats and tracking design
- **Context:** 0.0.4 tracks per-evaluation `curr_F`, `curr_CR`, `corrected`, `CS`, `ED`, `corr_so_far`, `popmean`, `popstd` and `F_Memory_mean`, for logging through ioh. It requires a ~50-line user wrapper.
- **Decisions:** which statistics to keep or add; per-generation vs per-evaluation granularity; opt-in flag (cost); how they are exposed (a struct readable from Python, a callback hook per generation, or a ready-made ioh logging adapter, D-B8).
- **Status:** DECIDED (2026-11-19): for v1, keep the current set of tracked statistics (0.0.4 `TrackedStats` equivalents) in a stats object readable from Python. The direction is a **customisable stats object** where users choose what to track; recorded as a post-1.0 feature request (FEATURE_REQUESTS.md).
- **Amendment (2026-12-22, FR-1):** `track=[...]` on the Python front ends (names from a catalogue, `modde._tracking.STATISTICS`, or user callables `f(opt)`), recorded once per generation in `opt.history` (always `generation`, `evaluations`, `best_f`). Computed in Python from the state, so the C++ core and the per-evaluation tracking mode are unchanged; statistics that are not tracked cost nothing. New catalogue entries: `lambda_`, `archive_size`, `diversity`, `F_mean`, `CR_mean`, `CR_memory_mean`. Alternatives considered: a catalogue in the C++ core (more work, only helps per-evaluation statistics) and a bare per-generation callback (no catalogue or history).

### D-A21 🟠 Termination criteria and budget semantics
- **Options:** budget, target value, max generations, stagnation/convergence (none exist in 0.0.4), user callback.
- **Budget:** (a) stop exactly at the budget by evaluating only part of the last generation; (b) allow overshoot (0.0.4, KI-8).
- **Recommendation:** (a) exact, which is required for fair fixed-budget benchmarking. Unevaluated trials are discarded.
- **Status:** DECIDED (2026-11-19): implement exact budget termination **if it causes little slowdown** compared with allowing overshoot (measure it). Overshoot is not critical, since post-processing can handle it, so fall back to allowing it if exactness is costly. Other criteria: budget, target, max generations; no stagnation criteria in v1.

---

## B. Problem interface (ioh)

Facts from ioh 0.3.22: problems expose `meta_data.n_variables`,
`meta_data.optimization_type`, `meta_data.final_target`, `bounds.lb/ub`,
`state.evaluations`, `state.optimum_found` **and** `state.final_target_found`,
`state.current_best`. Calls accept 2D input (batch). `ioh.wrap_problem` wraps
custom functions. Suites include BBOB, CEC2013, CEC2022, PBO, ….

### D-B1 🔴 Accepted problem types
- **Options:** (a) ioh problems only (0.0.4's effective requirement: it reads `meta_data` and `state`); (b) any callable + `dim` + bounds, with ioh problems auto-detected; (c) callables are wrapped into ioh problems via `ioh.wrap_problem`.
- **Recommendation:** (b). ioh stays a dependency (or optional extra, D-B11), and the core never depends on it.
- **Status:** DECIDED (2026-11-19): (b). The core accepts any callable + `dim` + bounds, and ioh problems are auto-detected (dimension, bounds, target, optimisation type read from the problem). The core never depends on ioh. **Docs and examples must show that wrapping a custom function with `ioh.wrap_problem` is generally beneficial**, because it enables ioh logging (IOHanalyzer, tracked attributes) at no extra effort. Tutorial 1 shows the bare callable and the wrapped version side by side.
- **Amended (2026-11-19, via D-B3):** wrapping with `ioh.wrap_problem` becomes the *default* in the Python front end (opt-out possible), so the problem counts the budget. The C++ core still accepts any callable and never depends on ioh.

### D-B2 🟠 Source of bounds
- **Context:** 0.0.4 ignores problem bounds (KI-3).
- **Options:** for ioh problems, always use `problem.bounds` (an explicit user lb/ub is an error, or overrides with a warning?). For bare callables: bounds required, or default `[-5, 5]^d`?
- **Recommendation:** ioh → problem bounds. User override allowed but recorded as `USER` provenance. Callables → bounds **required** (no silent `[-5, 5]`).
- **Status:** DECIDED (2026-11-19): ioh problems supply their bounds. User overrides are recorded as `USER` provenance. For plain callables, bounds are **required** (no silent [-5, 5]) and are passed on to the ioh wrapper (D-B3).

### D-B3 🟠 Budget and target ownership
- **Context:** 0.0.4 stops on `problem.state.evaluations >= budget`, which breaks if a problem is reused without `reset()`, and on `state.optimum_found`. Budget defaults to `1e4 * d`.
- **Options:** count evaluations internally (recommended; works for callables) vs. read `problem.state.evaluations`. Target: use `state.final_target_found` (ioh's configurable final target) vs `optimum_found`. Is the budget required or defaulted?
- **Recommendation:** internal counter; use ioh's final target for ioh problems; budget required in `fmin`, and a documented default in the low-level API.
- **Status:** DECIDED (2026-11-19): **the evaluation budget is counted by the problem**, not by the optimizer, so no evaluation can go uncounted. Consequently **wrapping with ioh is the standard path**: the Python front end wraps a plain callable with `ioh.wrap_problem` (using the given bounds) unless the user opts out. Termination reads `problem.state.evaluations` and the ioh final target (`state.final_target_found`). The budget is required in `fmin`; the low-level default is 10 000·d. The C++ core stays independent of ioh: it receives a callable plus a way to query the evaluation count, so the speed tests can still run without ioh. **Reused problems (decided 2026-11-19):** if the problem already has evaluations when a run starts (e.g. when switching between algorithms on the same problem), modde **warns but does not fail**. Counting stays as normal: the budget applies to the problem's *total* evaluation count, so `problem.state.evaluations ≤ budget` always holds. Still to do: measure ioh's per-evaluation overhead in the D-A19 benchmarks.

### D-B4 🟠 Batch evaluation vs per-evaluation tracking with ioh loggers
- **Context:** ioh loggers can record attributes of the algorithm object (README example: `logged_attributes=['F', 'CR', 'corrected', …]`). With batch evaluation, the attribute values seen during a batch call are those of the generation, not of the individual.
- **Options:** (a) per-individual evaluation when tracking is on (slower, exact); (b) per-generation tracking only; (c) batch evaluation + a C++ hook that updates tracked attributes before each individual (requires per-individual calls into ioh anyway).
- **Recommendation:** (a): tracking mode switches to per-individual calls. Document the performance cost.
- **Status:** DECIDED (2026-11-19, in implementation): option (a). With `track_evaluations=True` the core calls the objective once per point (even for vectorised objectives) and updates the per-evaluation statistics before each call. Batch evaluation is used otherwise. Tested with an ioh `Analyzer` watching `curr_F`/`corrected` (`tests/test_api.py`, `tests/test_runs.py`); the full logging validation (WS3 §5.3a) runs in Phase 4.

### D-B5 🟢 Direct C++ linkage with IOHexperimenter
- **Context:** IOHexperimenter's C++ core is header-only. A C++ driver could benchmark DE without Python overhead.
- **Options:** never / optional C++ benchmark target / bindings that accept ioh's C++ problem objects directly (zero GIL), which needs a shared ABI with the ioh pybind11 module and is hard.
- **Recommendation:** an optional C++ benchmark target later. No cross-module C++ object passing.
- **Status:** DECIDED (2026-11-19): no direct C++ linkage with IOHexperimenter for now; an optional C++ benchmark target may come later (FR-8). No passing of C++ objects across modules.

### D-B6 🟢 Integer and mixed variables
- **Context:** ioh has integer problems. modcma added `integer_variables` (rounding + sigma floor).
- **Recommendation:** out of scope for v1. Keep `Settings` extensible.
- **Status:** DECIDED (2026-11-19): integer / mixed variables are out of scope for v1 (FR-9); `Settings` stays extensible.

### D-B7 🟠 Interaction with ioh constraint handling
- **Context:** ioh problems carry `bounds` with `enforced` / `penalty` behaviour and `add_constraint`. With `bound_correction=NONE`, DE evaluates infeasible points, and what ioh returns depends on its enforcement settings.
- **Decision:** define and document the semantics of `bound_correction=NONE` (evaluate as-is, pass-through to ioh), and whether general constraints are supported at all.
- **Status:** DECIDED (2026-11-19): with `bound_correction=NONE`, infeasible points are evaluated as-is (whatever the ioh problem's own bound handling does). General constraints are not supported in v1.

### D-B8 🟠 Logging and analysis integration
- **Decision:** ship a ready-made adapter (e.g. `modde.ioh.tracked(optimizer)`, or the optimizer exposing tracked properties directly) so `ioh.logger.Analyzer(...).watch(...)` / `ioh.Experiment(logged_attributes=...)` works without the 0.0.4 wrapper class.
- **Status:** POSTPONED (2026-11-19): a dedicated logging/analysis integration is a post-1.0 feature (FR-7). What exists stays as it is: `modde.ModularDE` exposes its statistics as plain attributes, which ioh loggers can already watch.
- **Amendment (2026-12-22, FR-7):** a constructor argument `log_to` on `ModularDE` (and `fmin`): a folder path creates an `ioh.logger.Analyzer` with every resolved setting, the preset and the modde version as experiment attributes and the seed as a run attribute, watching the tracked statistics (FR-1), closed when the run ends; an ioh logger of the user is attached and watched but left open (several runs in one data set). Chosen over a separate `modde.ioh_logger(opt, ...)` helper and a documentation recipe. Not for `AskTellDE`, which has no problem object.

### D-B9 🟠 Benchmark suites for validation
- **Context:** BBOB, CEC2013 and CEC2022 are available in ioh 0.3.22. CEC2014/2017, where the L-SHADE and jSO results were published, are **not**.
- **Options:** validate on available suites only; add CEC2014/2017 via external code (e.g. `wrap_problem` around a third-party implementation); compare against reference implementations instead of published tables.
- **Status:** DECIDED (2026-11-19): a **separate validation stage** (Phase 4b) runs the presets on CEC suites, wrapping external function implementations with `ioh.wrap_problem`. No explicit integration into ioh. Sub-decision (2026-11-20): wrap the **official C code** of the organisers, compiled unmodified, validated before use ([validation_results.md §4](validation_results.md)).

### D-B10 🟢 Maximisation problems
- **Context:** ioh problems carry `optimization_type`. 0.0.4 assumes minimisation.
- **Recommendation:** sign-flip internally when `optimization_type == MAX`. Report values in the original sign.
- **Status:** DECIDED (2026-11-19): sign flip for ioh problems with `optimization_type == MAX`; `best_f` in the original sign.
- **Amendment (2026-11-24, pre-release review):** *every* user-facing value is in the problem's sign: `best_f`, `fitness`, `trial_fitness`, `target` and `initial_fitness` (`target` was compared in the internal sign, so a maximisation target never stopped the run). Complete core `Settings` passed directly stay in the minimisation sign. `AskTellDE` minimises only (tell `-f`).

### D-B11 🟠 ioh as a hard or optional dependency
- **Recommendation:** keep it as a hard dependency (it is light and the main use case), but the core never imports it, so it can become optional later.
- **Status:** DECIDED (2026-11-19): **ioh is a hard dependency** (it is the standard evaluation path, D-B3). The C++ core still never includes or links ioh.

---

## C. Tuning interface (ConfigSpace)

Facts: ConfigSpace 1.2.2 installed, modern 1.x API (`ConfigurationSpace.add`,
`Categorical`, `Float`, `Integer`, `EqualsCondition`, `InCondition`,
`Forbidden*Relation/Clause`). modcma's `get_configspace(dim, add_popsize,
add_sigma, add_learning_rates)`:
- builds categoricals automatically by introspecting `Modules` (bool → `(default, not default)`, enum → default first);
- uses `UniformIntegerHyperparameter(log=True)` for population sizes and `NormalFloatHyperparameter(default, 0.3·distance-to-bound)` for floats;
- uses a single `ForbiddenGreaterThanRelation(mu0, lambda0)` and **no conditions**;
- `settings_from_config` passes only non-default numeric values, so derived defaults still apply.

### D-C1 🟠 ConfigSpace version
- **Recommendation:** require `ConfigSpace >= 1.0` (the 1.x API). The 0.x API differs (`add_hyperparameter`, etc.).
- **Status:** DECIDED (2026-11-19): `ConfigSpace >= 1.0` (in `pyproject.toml`).

### D-C2 🟠 Scope of the generated space
- **Options:** modules only; modules + numerics, toggled by flags (like modcma's `add_popsize`, …). Which numerics: `lambda0`, `F0`, `CR0`, `memory_size`, `archive_rate`, `p_best`, `lambda_min`, jDE τ's, SHADE scales, …?
- **Recommendation:** flags per group (`add_popsize`, `add_initial_FCR`, `add_adaptation_params`, …). Each group generated from the registry.
- **Status:** DECIDED (2026-11-19): `get_configspace(dim, add_popsize, add_initial_FCR, add_module_params)`; modules always included.

### D-C3 🟠 Source of truth for the space
- **Options:** (a) introspect bound enums (modcma); (b) the parameter registry (WS3), which also carries ranges, distributions and active-when conditions; (c) hand-written.
- **Recommendation:** (b). Introspection alone cannot know ranges or conditions.
- **Sub-decision:** where the registry lives: a C++ table bound to Python, or a Python/YAML file from which the C++ defaults are generated (or against which they are tested).
- **Status:** DECIDED (2026-11-19): (c). The registry is a single Python data module in the package (`src/modde/_registry.py`; plain Python, so no PyYAML dependency). C++ defaults are written by hand, and a test checks that the C++ defaults, the registry, the ConfigSpace and the generated docs tables agree.

### D-C4 🟠 Conditional hyperparameters
- **Context:** many parameters are only meaningful with a module: `memory_size` ↔ SHADE; `archive_rate` ↔ archive; `p_best` ↔ `mutation_reference=pbest`; jDE τ's ↔ jDE; `lambda_min` ↔ LPSR; opposition factor ↔ oppositional init.
- **Options:** (a) use ConfigSpace conditions (`EqualsCondition`, `InCondition`); (b) flat space where inactive parameters are ignored (modcma's approach).
- **Recommendation:** (a). It shrinks the effective search space, and SMAC handles conditions natively. Check that the target tuners (irace?) are fine with them.
- **Status:** DECIDED (2026-11-19): use ConfigSpace conditions wherever a parameter is only meaningful under a module setting. The "active when" column of the parameter registry is the source for these conditions.

### D-C5 🟠 How incompatibilities reach the tuner
- **Options:** (a) forbidden clauses generated from the interaction matrix; (b) design every combination to be valid (fix or redefine semantics) and use no forbiddens; (c) let resolution errors become crashed runs.
- **Recommendation:** (b) as the goal, with (a) only for truly impossible combinations. Avoid (c).
- **Status:** DECIDED (2026-11-19): every combination in the space is valid by design (tested: `test_every_sampled_configuration_is_valid`); forbidden clauses only for truly impossible combinations, none needed so far.

### D-C6 🟠 Dimension-dependent ranges
- **Context:** modcma uses absolute `lambda0 ∈ [1, 50·dim]`, so a space is tied to one dimension.
- **Options:** absolute population size vs. a multiplier of d (e.g. `lambda_factor ∈ [2, 30]`, λ = round(factor·d)), or a log-scale absolute size.
- **Recommendation:** a multiplier, which transfers across dimensions and suits per-dimension tuning studies. Also allow an absolute value outside the configspace.
- **Status:** DECIDED (2026-11-19): the ConfigSpace tunes **`lambda0` directly as an integer** (log scale), not as a multiplier of d, because good population sizes need not scale linearly with dimension. The space therefore depends on `dim` (as in modcma: `get_configspace(dim)`). The proposed range is [parents needed + 1, 50·d] with default 10·d, to be fixed in the registry.

### D-C7 🟢 Prior distributions for numerics
- **Options:** uniform (unbiased) vs normal around the default (modcma) vs log-scale.
- **Recommendation:** uniform or log-uniform by default. Normal priors only if requested (they bias tuners such as SMAC's initial design).
- **Status:** DECIDED (2026-11-19): uniform / log-uniform priors (as in the registry); no normal priors.

### D-C8 🟠 Round-trip API
- **Decisions:** functions `get_configspace`, `settings_from_config(dim, config, **overrides)`, `settings_from_dict`, and **also** `config_from_settings` (missing in modcma; useful for warm-starting tuners from presets). How a configuration distinguishes "explicitly tuned" from "default": with provenance (D-D1), every configured value is `USER`.
- **Status:** DECIDED (2026-11-19): `get_configspace`, `settings_from_config`, `settings_from_dict`, `settings_to_dict`, `config_from_settings`, `get_presets`, `preset_settings` (round trip tested).

### D-C9 🟠 ConfigSpace as a hard or optional dependency
- **Context:** modcma makes it a hard dependency.
- **New consideration (2026-11-19):** D-D2 defines the named presets as **ConfigSpace configurations**, so the presets (a core convenience) now need ConfigSpace. Options: (a) make ConfigSpace a hard dependency (simplest; it is pure Python and light); (b) keep it optional, storing presets internally as plain settings dicts and converting them to `Configuration` objects only when ConfigSpace is installed.
- **Recommendation (revised):** (a) hard dependency, since presets are a main entry point for users. (b) adds a second representation to keep in sync.
- **Status:** DECIDED (2026-11-19): (a) **ConfigSpace (≥ 1.0) is a hard dependency.**

### D-C10 🟢 Other tuners and formats
- **Decision:** support irace's parameter-file format (not provided by ConfigSpace), and Optuna/Hyperopt adapters?
- **Recommendation:** an irace exporter, if the group uses irace. Otherwise ConfigSpace only.
- **Status:** DECIDED (2026-11-19): ConfigSpace plus an **irace exporter** (`modde.irace`): parameter file with all conditions, initial-configurations file (default + presets), and `config_from_irace` for target runners. Validated by irace itself in CI (`irace-format` job).

### D-C11 🟠 Default configuration of the space
- **Decision:** which algorithm the space's default represents (classic DE/rand/1/bin? L-SHADE-like?). Tied to D-D2.
- **Status:** DECIDED (2026-11-19): the ConfigSpace default configuration is classic DE (see D-D2).

---

## D. Module semantics and parameter policy (WS3)

### D-D1 🔴 Policy for parameter conflicts and derived values
- **Options:** (a) silent adjust (0.0.4); (b) adjust + warning; (c) user values never adjusted, conflicts raise errors, derived values recorded with provenance and inspectable.
- **Recommendation:** (c).
- **Status:** DECIDED (2026-11-19): (c). User-set values are never adjusted. Conflicts raise a clear error naming the value and the module(s) involved. Derived values are recorded with their provenance (`USER` / `DEFAULT` / `DERIVED(by=…)`) and can be inspected on the resolved settings.

### D-D2 🟠 Default algorithm
- **Context:** the 0.0.4 defaults are uniform init, saturate, rand/1, bin, F=0.5, CR=0.5, λ=10d.
- **Options:** keep these, classic Storn & Price (F=0.5, CR=0.9), or an adaptive default (e.g. SHADE-like) for out-of-the-box performance.
- **Recommendation:** decide based on audience. For `fmin` users an adaptive default performs better. For a "baseline" the classic one is clearer. One option: modules default to classic, `fmin` defaults to a preset.
- **Status:** DECIDED (2026-11-19): the default (all modules at their defaults, and `fmin` without arguments) is **classic DE**: DE/rand/1/bin, F0 = 0.5, CR0 = 0.9, uniform initialisation, saturate bound correction, λ0 = 10·d. **Popular configurations are available as named aliases**: a dictionary mapping names (e.g. `"LSHADE"`, `"SHADE"`, `"JADE"`, `"jDE"`, `"DE/best/1/bin"`, …) to their ConfigSpace realizations (`Configuration` objects of `get_configspace(dim)`), usable directly with `settings_from_config` / `fmin`. Because some preset values depend on `dim` (e.g. L-SHADE's 18·d), the dictionary is built per dimension (e.g. `get_presets(dim)`). Exact preset list is fixed in Phase 1.

### D-D3 🔴 Literature fidelity vs. 0.0.4 behaviour
- **Context:** archive/KNOWN_ISSUES_0.0.4.md §B (KI-20…28): Lehmer mean, jSO caps, jDE success rule, distinct parents, weighted-F scope, `pbest_value` semantics, archive init, archive term, LPSR minimum.
- **Options per item:** fix to the literature; keep the 0.0.4 behaviour as a named variant; keep the 0.0.4 behaviour and document it.
- **Recommendation:** the literature is the default. Keep a 0.0.4 variant only where the GECCO'23 results depend on it and reproducibility of those results matters. Bugs (KI-1…15) are simply fixed.
- **Status:** DECIDED (2026-11-19): all bugs in archive/KNOWN_ISSUES_0.0.4.md §A (KI-1…15) are fixed in the port. All paper deviations (KI-20…28) move to the paper version; the 0.0.4 behaviour is not kept as an option. Each change is documented by a before/after impact report on BBOB d = 5, 20 (module alone + defaults, and L-SHADE with/without the change): [studies/paper_deviations/](studies/paper_deviations/).

### D-D4 🟠 Archive and memory sizing
- **Options:** archive as absolute size vs rate × λ (JADE: 1.0; L-SHADE: 2.6; 0.0.4: 2.0 forced). Behaviour under LPSR (shrink with λ?). Default `memory_size` (SHADE: H = N; L-SHADE: 6; 0.0.4: 100).
- **Recommendation:** `archive_rate` (default 1.0 or 2.6?) and capacity tracking current λ; a single `memory_size` default; presets carry paper values.
- **Status:** DECIDED (2026-11-19): `archive_rate` (capacity = round(rate × current λ), so the archive shrinks with LPSR as in L-SHADE), default 1.0 (JADE). `memory_size` default 6 (L-SHADE). Presets carry paper values.

### D-D5 🟠 LPSR end population
- **Options:** derived from the mutation's parent needs (0.0.4) vs explicit `lambda_min` with default 4 (L-SHADE) and validation against parent needs.
- **Recommendation:** explicit `lambda_min`.
- **Status:** DECIDED (2026-11-19): explicit `lambda_min` setting. Its default is derived as max(4, parents needed + 1) (`DERIVED` provenance). A user value below what the mutation needs raises an error (D-D1).

### D-D6 🟠 Population-size specification and default
- **Options:** absolute `lambda0`, `lambda_factor × d`, or both. Default 10d vs other (e.g. 18d L-SHADE, 25·log(d)·√d jSO). The default must not depend on LPSR (KI-31).
- **Status:** DECIDED (2026-11-19): **`lambda0` is a true integer parameter** with a single default of 10·d for every configuration. LPSR (or any other module) never changes that default (fixes KI-31); LPSR only uses `lambda0` as its starting size. Presets set their own values (e.g. L-SHADE 18·d). See D-C6 for tuning.

### D-D7 🟠 Budget enforcement mid-generation
- See D-A21. Additional question: in a partial final generation, are the evaluated trials still selected? (Yes, for any-time correctness.)
- **Status:** DECIDED (2026-11-19): covered by D-A21 (exact budget if cheap; overshoot acceptable otherwise).

### D-D8 🟠 Parent selection rules
- **Options:** require mutually distinct parents (classic DE) and raise an error if λ is too small, vs allow repeats (0.0.4). Is the archive drawn from P ∪ A or from A only (KI-27)?
- **Recommendation:** distinct parents; P ∪ A, following JADE.
- **Status:** DECIDED (2026-11-19): covered by KI-23 and KI-27 (paper versions). Parents are mutually distinct and distinct from the target; the archive term draws from P ∪ A. A population too small for the required distinct parents raises an error (D-D1).

### D-D9 🟠 F/CR specification API
- **Options:** scalars only; scalars or per-individual arrays; distributions (e.g. "F ~ U(0.4, 0.9) each generation" as a non-adaptive module).
- **Recommendation:** scalar `F0`/`CR0`. Arrays only via the low-level API.
- **Status:** DECIDED (2026-11-19): scalar `F0` and `CR0` in the Settings. Per-individual arrays only through the low-level runtime API.

### D-D10 🟠 v1 module scope
- See D-A17. List the modules to drop (if any: e.g. `shade_modified`, `exps`?) and to add.
- **Status:** DECIDED (2026-11-19): **keep every module option currently implemented** (incl. `shade_modified`, `oversampling_factor`, `eigenvalue_crossover`, all bound corrections). **Add a paper-accurate L-SHADE adaptation option** (e.g. `adaptation_method_CR = LSHADE`): weighted Lehmer mean for the CR memory plus L-SHADE's terminal-value rule (a memory slot whose successful CRs are all 0 becomes terminal, and CR = 0 is used from then on). It makes a faithful L-SHADE preset possible; it is the only option added before 1.0 (an exception to D-A17).

### D-D15 🟢 Archive content: replaced parents or successful trials
- **Context:** Phase 4b (validation_results.md §4, KI-48). The papers (JADE, SHADE, L-SHADE) archive the replaced **parents**; modde does too. Tanabe's L-SHADE code archives the successful **trial vectors**, and the published CEC2014 L-SHADE results were produced with it. With it, the reference reproduces the published runs almost exactly, and it converges faster mid-run.
- **Options:** (a) keep the paper behaviour only (current); (b) add an option, e.g. `archive_content ∈ {PARENTS, TRIALS}` (default PARENTS), so the code's behaviour is available and tunable; (c) (b) plus a preset that reproduces the published L-SHADE code.
- **Recommendation:** (b). It is cheap (one branch at archive insertion), makes the published results reproducible, and is an interesting tunable choice in its own right. It would be a second exception to D-A17.
- **Status:** DECIDED (2026-11-23): **(b)**. Module `archive_content ∈ {PARENTS, TRIALS}`, default `PARENTS`, active when `use_archive`; tunable (group `modules`). Second exception to D-A17. The `L-SHADE` preset stays paper-accurate (PARENTS); `preset="L-SHADE", archive_content="TRIALS"` reproduces Tanabe's code (validation_results.md §4).

### D-D11 🟠 Oppositional generation semantics
- **Decisions:** where it sits in the generation (before/after adapt); whether selection is (λ + λ) truncation; whether it consumes budget (yes) and respects the budget limit; how F/CR/memory follow reordered individuals; whether the jumping probability is a module or a numeric setting.
- **Status:** DECIDED (2026-11-19): oppositional generation runs after selection and before adaptation. Opposite points use the current population's per-dimension bounds (KI-6 fix). The best λ of population ∪ opposite points are kept. Opposite points inherit F/CR from their source individual. Their evaluations count towards the budget and are cut off at the budget. Configured as an on/off module plus a `jump_rate` setting, default 0.3 (Rahnamayan et al., ODE).

### D-D12 🟠 Ask-tell parity
- **Decision:** must ask-tell produce **identical** trajectories to `run()` for the same seed? Recommended: yes, as a tested invariant.
- **Status:** DECIDED (2026-11-19): ask-tell gives identical trajectories to `run()` for the same seed (tested).

### D-D13 🟠 Reproducibility guarantee
- See D-A13. Also: what changes count as "behaviour-changing" and need a changelog entry and a new regression snapshot.
- **Status:** DECIDED (2026-11-19): covered by D-A13 (same seed → same result on the same platform and version; documented).

### D-D14 🟠 Validation acceptance criteria
- **Decision:** when a module or preset counts as "validated". Proposed: operator tests pass, invariants hold for N random configurations, and the preset is statistically indistinguishable (or not significantly worse, α = 0.05, ≥ 25 runs) from the reference implementation on the agreed suite.
- **Status:** DECIDED (2026-11-19): a module or preset counts as validated when (1) its operator-level tests pass, (2) the invariant tests hold over sampled configurations, and (3) for presets, it is not significantly worse than the reference implementation or published results on the agreed suite (≥ 25 runs, α = 0.05).

---

## E. Documentation and project

### D-E1 🟠 Documentation tooling
- **Options:** Sphinx (+ autodoc/napoleon, `myst-nb` for notebooks; modcma uses Read the Docs) vs MkDocs Material (+ `mkdocstrings`, `mkdocs-jupyter`).
- **Constraint:** the API docs must come from nanobind stubs and docstrings. Both handle `.pyi` with some setup.
- **Status:** DECIDED (2026-11-19): MkDocs Material + mkdocs-jupyter + mkdocstrings.

### D-E2 🟢 Hosting
- **Options:** Read the Docs vs GitHub Pages.
- **Status:** DECIDED (2026-11-19): **GitHub Pages**, deployed by `.github/workflows/docs.yml` (strict build on pull requests, publish from `master`). Repository setting needed once: Settings → Pages → Source: *GitHub Actions*.

### D-E3 🟠 Tutorial format
- **Options:** Jupyter notebooks (rendered, executed in CI) vs plain scripts (+ literalinclude).
- **Status:** DECIDED (2026-11-19): **Jupyter notebooks** as the getting-started material (`docs/notebooks/`, executed on every docs build). The docs must have a clear section listing **all tunable parameters with references to the relevant papers**: `docs/parameters.md`, generated from the registry at build time.

### D-E4 🟠 Versioning and naming
- **Options:** `1.0.0` (signals the rewrite and the breaking API) vs `0.1.0`. Same PyPI name `modde`.
- **Recommendation:** pre-releases `1.0.0a*` during Phases 3–4, then 1.0.0.
- **Status:** DECIDED (2026-11-19): version `1.0.0a1` now (pre-releases `1.0.0a*` during Phases 3–4), then 1.0.0. Same PyPI name `modde`. Nothing is published without the author's go-ahead.

### D-E5 🟢 Repository home
- **Context:** the repo is `Dvermetten/ModDE`; modcma lives under the `IOHprofiler` org.
- **Options:** keep it, or move it to `IOHprofiler/ModularDE` for discoverability next to modcma and ioh.
- **Status:** DECIDED (2026-11-19) (no recommendation existed; most conservative choice): keep `Dvermetten/ModDE` until 1.0; reconsider moving to the IOHprofiler organisation at the 1.0 release.

### D-E6 🟠 Code reuse from modcma and licensing
- **Decision:** which modcma C++ code to reuse (Sobol/Halton samplers, bound corrections, `Population`, `ndtr_ndtri.cpp`), and how to attribute it. Both projects are MIT.
- **Finding (Phase 2, 2026-11-19):** modcma's `src/sobol.cpp` is John Burkardt's code under the **GNU LGPL**, not MIT, so it was not reused. modde has its own Sobol (Joe & Kuo direction numbers, BSD-style licence shipped in `src/modde/_licenses/`) and Halton. **No modcma code is currently used**; everything else was written from the spec.
- **Status:** DECIDED (2026-11-19): no modcma code is reused (its Sobol code is LGPL). Revisit only if reuse comes up.

### D-E7 🟢 Docstring source for C++ objects
- **Options:** docstrings written in `bindings.cpp` (single place, appears in stubs) vs Doxygen in headers + Breathe.
- **Recommendation:** in `bindings.cpp`, generated from the registry where possible.
- **Status:** DECIDED (2026-11-19): C++ docstrings in `src/bindings.cpp` → generated `modde/_core.pyi`; numpy-style docstrings in Python.

### D-E8 🟢 Test framework
- **Options:** Python-only tests (pytest via the bindings) vs also C++ unit tests (Catch2/GoogleTest).
- **Recommendation:** pytest for almost everything; a minimal C++ test target only for things not reachable from Python.
- **Status:** DECIDED (2026-11-19): pytest for everything; a C++ test target only if something becomes unreachable from Python (none so far).

## F. Phase 6: cleanup and scope extension (after 1.0)

Sections A–E are the 1.0 decisions, all closed. Plan: [04_scope_extension.md](04_scope_extension.md).

### D-F1 🟢 Removal of `modde.legacy` (plan A-1)
- **Status:** DECIDED (2026-11-24): **not removed yet.** The deprecation is announced now (changelog, docs, a `FutureWarning` on import, which users see by default, instead of the hidden `DeprecationWarning`), without a removal version, to give users time to migrate. scipy stays a dependency until the removal.

### D-F2 🟢 Finished planning documents (plan A-2)
- **Status:** DECIDED (2026-11-24): archived in `dev/archive/`. The validation results (`validation_results.md`), the known issues found during validation (KI-48 and later, `KNOWN_ISSUES.md`) and the speed baseline (`benchmarks.md`) stay in `dev/`.

### D-F3 🟢 Literature survey report (plan A-3)
- **Status:** DECIDED (2026-11-24): stays local in `dev/studies/` (not in git). The plan summarises what it needs.

### D-F4 🟠 Milestone order and target presets (plan B-1, B-2)
- **Status:** DECIDED (2026-11-24): M6.1 → M6.6 in the proposed order. Target presets: `jSO`, `JADE`, `NL-SHADE-RSP`, `LSHADE-RSP` (paper-exact, validated against the authors' code where available) and an approximate `L-SRTDE-like`.

### D-F5 🟠 Operator-dispatch refactor (plan B-3, M6.5)
- **Status:** DECIDED (2026-11-24): only if the **CPU time of the standard configurations** stays within a few percent of 1.0 (measured as core overhead with a null objective, the worst case; the author set the limits to what the development laptop can resolve: 5 % overall, 10 % per configuration, 25 % per single measurement, from four A/A runs). Prototype first and measure; if the limit cannot be met, M6.5 is dropped or redesigned. The same check runs after every milestone (M6.0).

### D-F6 🟢 Bit-reproducibility across platforms (plan B-4, FR-4)
- **Status:** DECIDED (2026-11-24): not in Phase 6 for now; stays in the backlog.

### D-F7 🟠 Priors on the module options of the configuration space
- **Context:** tuning would benefit from sampling options that rarely help less often (e.g. 90/10 for a niche boolean). ConfigSpace supports categorical weights; they affect random sampling, SMAC's initial design and prior-guided acquisition, not irace (its parameter file has no weights).
- **Status:** DECIDED (2026-11-25): an **opt-in flag** `get_configspace(dim, priors=False)`; `True` uses modde's table `modde._priors.OPTION_PRIORS`, a mapping gives user weights. Every option keeps a positive weight; the default space stays uniform (amends D-C7 only for this flag). The weights are **data-driven**: the pairwise interaction study around classic DE cannot provide them (it misses higher-order synergies: SHADE, the archive and population reduction never help in a pair, yet together with current-to-pbest they form L-SHADE), so a dedicated study samples whole configurations uniformly and measures how much each option is over-represented among the best configurations per problem (`dev/studies/priors/`, to run on a server). **Amended (2026-12-22):** the table holds the weights of study v1 (1.0.0 space, see §B3a of the plan). Weighting rule: an option enriched ≥ 1.25× among the elite of some function (geometric mean over its dimensions) is needed there and keeps weight 1, even where it hurts elsewhere; any other option gets its median enrichment over all cells relative to the module's best option (floor 0.1). The first rule (geometric-mean enrichment over all cells) penalised specialists such as eigen crossover (0.54) and was dropped. `mutation_base="TARGET"` is set to 1 by hand: the best all-round configurations use it, which the per-cell enrichment does not see. Numeric parameters stay uniform (D-C7).

### D-F8 🟢 Scope of the M6.3 modules
- **Context:** the plan listed donor selection per role (base, r1, r2) with uniform, linear-rank, exponential-rank and tournament policies, and success-rate coupled p and F.
- **Status:** DECIDED (2026-11-30): implemented what the target algorithms' code uses: `donor_selection` (`UNIFORM`, `LINEAR_RANK`, `EXP_RANK` with `rank_pressure`) for the members of the difference vectors (`donor_selection_roles`: R1, R2, BOTH), `pbest_sampling="SUCCESS_RATE"` (`pbest_rate_sr`, `pbest_rate_decay`) and `adaptation_method_F="SUCCESS_RATE"` (constants fixed, as in L-SRTDE). Tournament selection and ranked base vectors are left out (no target algorithm uses them; easy to add as further options). Ranked draws use their own drawing path, so the `UNIFORM` path and its random stream are unchanged. `memory_fixed_slot` became a categorical (`NONE`, `LAST`, `EXTRA`) to express LSHADE-RSP's extra slot; it was a boolean only in unreleased Phase 6 code. LSHADE-RSP's `ArchiveProb` parameter is unused in its code and is not a setting.

### D-F9 🟢 Scope of the M6.4 modules
- **Context:** the plan listed eigen crossover with a probability and from a subset, crossover-rate sorting, F/CR repair choices (regenerate / reflect / truncate; F cap 1 or 1.2) and a per-individual binomial/exponential mix.
- **Status:** DECIDED (2026-12-01): implemented `eigen_crossover_prob`, `eigen_crossover_subset` (`ALL`, `BEST`, `NEAREST_BEST`) with `eigen_crossover_subset_size`, `CR_sorting`, and `crossover="BIN_EXP"` with `crossover_exp_prob`, `crossover_bin_CR` (`ADAPTED`, `RAMP`) and `crossover_exp_wrap`. Following the authors' code (KI-54, KI-55), the binomial/exponential choice and the eigen decision are made **once per generation**; a per-individual choice is left to the operator dispatch of M6.5. **No repair options:** every author code available (SHADE, L-SHADE, iL-SHADE, jSO, LSHADE-RSP, LSHADE-cnEpSin, NL-SHADE-RSP, NL-SHADE-LBC, L-SRTDE) redraws F ≤ 0, truncates F at 1 and clips CR, which modde already does; reflection and CR resampling come only from a port or from papers without code, and jDE's wider F range (j2020, jDE100) is already `jde_F_lower` / `jde_F_width`. Each probability of 1 draws nothing, so the default random stream is unchanged.

### D-F10 🟢 Scope of the M6.5 operator dispatch and ensembles
- **Context:** the plan made M6.5 conditional on the CPU limits (D-F5) and listed K arms with an assignment rule (probabilities, population shares, EPSDE keep-on-success) and a credit rule (success counts or relative improvement, floor).
- **Status:** DECIDED (2026-12-02): **go**. The operators run once per *scope* (the run's settings on every individual, or one scope per arm); without an ensemble that is the single 1.0 path with the same random stream, and the M6.0 check passed. Implemented `ensemble` (a list of arms, each a dict of mutation, crossover and F/CR settings that differ from the run's; run-level settings in an arm are an error), `ensemble_assignment` (`ROULETTE` IMODE, `SUS` SaDE, `SHARES` MPEDE), `ensemble_credit` (`SUCCESS_RATE` SaDE, `IMPROVEMENT` IMODE, `REWARD` MPEDE, `NONE`), `ensemble_shared_FCR` (one F/CR control and memory for all arms, IMODE; default: one per arm, SaDE/MPEDE), `ensemble_window` and `ensemble_floor` with the codes' constants as per-rule defaults (KI-56). Rules follow the code where it differs from the paper. **Not done:** EPSDE's keep-on-success (its code does not do it either; its parameter pools are an F/CR method of their own), SaDE's and IMODE's own operators and parameter rules (hence no preset), MPEDE's copying of the best into every group, and the ensemble in the ConfigSpace (a space over arms needs fixed arm slots with conditional settings). An arm without F/CR adaptation uses its own `F0`/`CR0`; jDE values stay with the individual.

## D-F11 🟢 Scope of M6.6 (small operators, NL-SHADE-RSP)
- **Context:** the plan listed BDVS/NSO acceptance after k failures, ordered donors, the adaptive archive probability, DE/current-to-rand/1 without crossover, and the `NL-SHADE-RSP` preset (B1 rule 2: constants from the authors' code).
- **Status:** DECIDED (2026-12-02): implemented from the authors' code (KI-57, KI-58): `mutation_reference_scale` (`F`, `UNIFORM` CoDE/MPEDE, `UNIFORM_PER_COORDINATE` EPSDE) with `crossover = NONE`, which together give current-to-rand/1; `mutation_ordered_donors` (mLSHADE-RL's current-to-ord_pbest, generalised to any reference); `archive_selection = ADAPTIVE` (NL-SHADE-RSP's p_A, with the code's averaging); `pbest_exclude_until`; and NL-SHADE-RSP's memory rules `memory_terminal_CR = RESET`, `memory_no_success = RESET` and `memory_F_record = LAST`. The last reproduces a quirk of the code (every success records the last F drawn); it is an option, not the default, so that the preset reproduces the code. Preset `NL-SHADE-RSP` validated against the code on CEC2017 (validation_results.md §7: 0/3 of 406 checkpoints differ). `memory_size` in the ConfigSpace now ranges up to max(100, 20d). **Deferred:** BDVS/NSO: no code is available and the papers are not openly accessible, so its threshold and bookkeeping cannot be taken from a primary source; it can follow when the paper or code is at hand (the per-individual failure counter of B2 would come with it). SPS donor sources are not done either.

### D-F12 🟢 Diverging populations without bound correction
- **Context:** the prior study found three BBOB f5 runs (bound_correction `NONE`, small λ, F ≈ 1) whose population drifted beyond the box on f5's flat region until coordinates overflowed (10¹⁵⁴ → NaN in the eigen crossover; 10³⁰⁵ → −inf in mutation). modde treated the NaN values as +inf, but kept passing non-finite points to the objective (up to 38 % of the budget).
- **Options:** (1) do not evaluate trials with non-finite coordinates (f = +inf, no budget used); (2) leave the run alone and warn once when the population has diverged.
- **Status:** DECIDED (2026-12-22, author): **(2)**. Skipping evaluations would be the optimizer second-guessing what the configured algorithm does, i.e. unintended behaviour; diverging under `NONE` is the algorithm's own dynamics. `update_stats()` records `max_offset` (largest distance from the box centre in box widths); the front ends warn once above 10¹⁰ (spec/settings.md §4).

---

## Decision log

| Date | Decision | Affects |
|------|----------|---------|
| 2026-11-19 | Bindings use **nanobind**. modcma is inspiration only; its choices are not adopted by default. | D-A1, all of WS1 |
| 2026-11-19 | No `-march=native` / host-specific flags in distributed wheels. | D-A18 |
| 2026-11-19 | All bugs in KNOWN_ISSUES §A (KI-1…15) are fixed in the port. | D-D3, KNOWN_ISSUES |
| 2026-11-19 | Paper deviations (KI-20…28) all move to the **paper version**. Each gets a short before/after report (BBOB d = 5, 20; module + defaults; L-SHADE with/without). | D-D3, KNOWN_ISSUES §B, studies/paper_deviations |
| 2026-11-19 | Batch evaluation vs per-individual ioh logging: resolve during implementation; the result must pass a dedicated logging validation test. | D-B4, WS3 §5.3a |
| 2026-11-19 | ConfigSpace uses **conditional parameters** where a parameter only makes sense under a module setting. | D-C4 |
| 2026-11-19 | CEC2014/2017 (and other suites not in ioh) are tested in a **separate stage** (Phase 4b) via `ioh.wrap_problem`; no integration into ioh. | D-B9, WS3 §5.6 |
| 2026-11-19 | Build: scikit-build-core + CMake; Eigen as git submodule; C++17; virtual strategy classes. | D-A2, D-A3, D-A4, D-A7 |
| 2026-11-19 | 0.0.4 Python code kept as deprecated legacy, removed once the new package is stable. | D-A5 |
| 2026-11-19 | modcma-style object model; `lambda0`/`F0`/`CR0`; UPPERCASE enums; integer `mutation_n_comps` (ConfigSpace range {1, 2}; validity of 0 to be checked). | D-A6 |
| 2026-11-19 | Python extensibility limited to selected hooks; more after 1.0 if needed. | D-A8 |
| 2026-11-19 | `d × n` internally, `n × d` in Python; breaking changes acceptable. Full split step API exposed. | D-A9, D-A10 |
| 2026-11-19 | Batch evaluation default + per-individual fallback, with a speed test. Generation-level ask-tell + per-individual wrapper. | D-A11, D-A12 |
| 2026-11-19 | Reproducibility: same seed → same result on same platform/version only; documented. | D-A13 |
| 2026-11-20 | CEC suites: wrap the organisers' official C code (unmodified), validated before use. | D-B9 |
| 2026-11-20 | Regression snapshot compared with tolerance (last-bit differences between builds). | D-A13 |
| 2026-11-23 | New module `archive_content` (PARENTS / TRIALS); second exception to D-A17. | D-D15 |
| 2026-11-23 | macOS wheels (arm64 + x86_64) and macOS CI before 1.0. | D-A18 |
| 2026-11-24 | Pre-release review (author-approved fixes): NaN objective values = +inf with a warning; infinite SHADE gains get weight 0; ioh's final target ends the generation (core `stop_requested`); maximisation values in the problem's sign; writes to the optimizer state are forwarded to the core with shape checks; `settings=` cannot be combined with other settings, nor `preset` with `config`; unevaluated trials never win; derived `lambda_min <= lambda0`; finite bounds required. Spec updated (settings, adaptation, population size, crossover, opposition, selection). | D-B10, D-D1, D-A12 |
| 2026-11-24 | Random permutations by explicit Fisher-Yates instead of `std::shuffle` (its algorithm changed between MSVC releases: Windows CI failed on HALTON/LHS). The standard distributions stay (FR-4). | D-A13 |
| 2026-11-19 | All samplers kept; double precision; no parallelisation in core. | D-A14, D-A15, D-A16 |
| 2026-11-19 | No new modules in v1; scope extension becomes Workstream 4 / Phase 6. | D-A17 |
| 2026-11-19 | Python ≥ 3.10; CI on Windows + Linux with Python 3.11. | D-A18 |
| 2026-11-19 | Speed metrics: overhead per evaluation + total time for repeated runs; target ≈ 20×; maintainability first. | D-A19 |
| 2026-11-19 | Stats: keep the 0.0.4 tracked set for v1; customisable stats object is a post-1.0 feature request. | D-A20 |
| 2026-11-19 | Exact budget termination if cheap; overshoot otherwise acceptable. | D-A21 |
| 2026-11-19 | Parameter policy: user values never overridden, conflicts raise errors, provenance recorded. | D-D1 |
| 2026-11-19 | Any callable accepted (ioh auto-detected); examples show that wrapping with `ioh.wrap_problem` is beneficial for logging. | D-B1, WS2 |
| 2026-11-19 | Parameter registry: one Python data module (`src/modde/_registry.py`); C++ defaults hand-written and checked by a test. | D-C3 |
| 2026-11-19 | Keep all current module options; add a paper-accurate L-SHADE adaptation option (Lehmer CR + terminal value). | D-D10 |
| 2026-11-19 | `lambda0` is a true parameter, default 10·d for every configuration, never changed by LPSR; tuned directly (not as a multiplier) in a dim-dependent ConfigSpace. | D-D6, D-C6 |
| 2026-11-19 | `archive_rate` default 1.0 (shrinks with λ); `memory_size` default 6; explicit `lambda_min` (default max(4, parents+1)); scalar `F0`/`CR0`. | D-D4, D-D5, D-D9 |
| 2026-11-19 | Default = classic DE (DE/rand/1/bin, F0 0.5, CR0 0.9), also for `fmin`; popular configurations as named aliases mapping to ConfigSpace configurations, built per dimension. | D-D2, D-C11 |
| 2026-11-19 | Oppositional generation semantics fixed (after selection, per-dimension bounds, (λ+λ) truncation, inherit F/CR, budgeted, `jump_rate` 0.3). | D-D11 |
| 2026-11-19 | Closed as covered by earlier decisions: D-D7 (D-A21), D-D8 (KI-23/27), D-D13 (D-A13). | D-D7, D-D8, D-D13 |
| 2026-11-19 | Budget is counted by the problem; the front end wraps plain callables with ioh by default; ioh becomes a hard dependency; bounds required for plain callables; NONE correction evaluates infeasible points as-is. | D-B1 (amended), D-B2, D-B3, D-B7, D-B11 |
| 2026-11-19 | ConfigSpace (≥ 1.0) is a hard dependency. | D-C9 |
| 2026-11-19 | Problem with existing evaluations at start: warn, don't fail; budget applies to the problem's total count (`evaluations ≤ budget`). | D-B3 |
| 2026-11-19 | Implement quasi-oppositional initialisation using `oppositional_initialization_factor` (KI-37): `oppositional_initialization ∈ {NONE, OPPOSITE, QUASI_OPPOSITE}`, factor scales the opposite point toward the centre. | D-D10, KI-37 |
| 2026-11-19 | Phase 1 spec review: renamed settings, fixed constant schedules, F0/CR0 as SHADE memory init, and the eigen-crossover note accepted. Bound-correction references taken from the ModDE paper; preset verification deferred. M1 reached. | spec/README.md |
| 2026-11-19 | Docs hosted on GitHub Pages; Jupyter notebooks as getting-started material; a generated page listing all tunable parameters with paper references. | D-E2, D-E3 |
| 2026-11-19 | Phase 3 implemented the recommendations of D-E1 (MkDocs Material), D-C2, D-C8, D-C10, D-B8, D-B10, D-D12 and D-E7; awaiting confirmation. | Phase 3 |
| 2026-11-19 | irace exporter added (D-C10); dedicated logging integration postponed (D-B8 → FR-7). | D-C10, D-B8 |
| 2026-11-19 | Phase 3 recommendations confirmed (D-B10, D-C2, D-C8, D-D12, D-E1, D-E7). Remaining open decisions closed with their recommendations: D-B5, D-B6, D-C1, D-C5, D-C7, D-D14, D-E4 (version 1.0.0a1), D-E5 (keep the repository until 1.0), D-E6, D-E8. | all |
| 2026-11-19 | Reference-variant validation uses **modde's own independent reference implementations**, written from the original papers (not pyade or other third-party code, whose correctness is not vouched for). | D-D14, WS3 §5.4 |
| 2026-11-19 | D-A6 follow-up (interaction study): `mutation_n_comps = 0` stays allowed in the API (it works well with a reference term, current-to-X/0) and stays out of the ConfigSpace range {1, 2}. Resolution warns when it is combined with `mutation_reference = NONE` (crossover only; with a BEST base the population collapses). | D-A6, WS3 §5.3 |
| 2026-12-01 | M6.4 scope: per-generation BIN_EXP crossover with NL-SHADE-RSP's ramp and non-wrapping block, eigen crossover with probability and subset, CR sorting; no F/CR repair options (D-F9). | D-F9 |
| 2026-12-02 | M6.6: current-to-rand (reference scale + crossover NONE), ordered donors, adaptive archive probability, pbest_exclude_until, NL-SHADE-RSP memory rules; preset `NL-SHADE-RSP` reproduces the authors' code; BDVS deferred (no code or open paper) (D-F11). | spec/mutation.md, selection_archive.md, adaptation.md |
| 2026-12-02 | M6.5 go (CPU check passed): operator scopes, ensemble with ROULETTE/SUS/SHARES assignment and SUCCESS_RATE/IMPROVEMENT/REWARD/NONE credit from the authors' code; no ensemble preset, not in the ConfigSpace (D-F10). | spec/ensemble.md, ensemble.cpp |
| 2026-11-30 | M6.3 scope: rank-based donor selection for difference vectors, success-rate p and F; no tournament or ranked base (D-F8). | D-F8 |
| 2026-11-25 | Opt-in priors for the configuration space, weights from a dedicated study (D-F7). | D-F7, D-C7 |
| 2026-11-24 | Phase 6 plan decisions: `modde.legacy` deprecation announced without a removal version; finished plans archived; survey report stays local; milestones M6.1–M6.6 in order with presets jSO, JADE, NL-SHADE-RSP, LSHADE-RSP and L-SRTDE-like; operator refactor only within a few percent CPU time; FR-4 deferred. | D-F1 … D-F6 |
| 2026-12-22 | Priors table filled from prior study v1 (1.0.0 space); weight 1 for options needed on some function, median enrichment otherwise; TARGET base set to 1 by hand. Phase 6 options keep weight 1 until a rerun (D-F7). | D-F7, `_priors.py` |
| 2026-12-22 | FR-1: `track=[...]` and per-generation `history` in the Python front ends; FR-7: `log_to` on `ModularDE`; FR-6: Linux aarch64 wheels. | D-A20, D-B8, D-A18 |
| 2026-12-22 | Diverging populations (bound_correction NONE) are warned about once, not altered (D-F12). | D-F12 |
