# Known issues

Differences between reference code and papers, found during validation. They are not issues
in modde; they are recorded because they explain differences from published results.
The audit of the 0.0.4 code (KI-1 to KI-47, all resolved in 1.0) is archived in
[archive/KNOWN_ISSUES_0.0.4.md](archive/KNOWN_ISSUES_0.0.4.md). New entries continue the numbering.

| ID | Finding | Effect | Source |
|----|---------|--------|--------|
| KI-48 | Tanabe's L-SHADE code (CEC2014) archives the successful **trial vector**, not the replaced parent: the child is copied into the population before the archive insertion. jSO fixes it. modde follows the paper by default (parents); `archive_content="TRIALS"` gives the code's behaviour (D-D15). In that code a terminal CR memory slot also does not stay terminal (the slot is reset to 0 before the update). | Explains modde's later mid-run convergence vs. the published L-SHADE data; with the trial-vector archive the reference reproduces the published runs (3 of 420 checkpoint cells differ). See validation_results.md §4, D-D15. | `LSHADE_CEC2014/lshade.cc:171-187, 199-221` (CEC2014 archive) |
| KI-49 | CEC2017 F9 (Levy): the optimum is at `o + M⁻¹·1`, not at the shift `o`. The official code's `%Lf` data reads are only correct where `long double = double`. | Relevant for anyone wrapping the CEC2017 code (optimum location, Linux builds). | official `cec17_test_func.cpp` |
