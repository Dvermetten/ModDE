# Known issues

Differences between reference code and papers, found during validation. They are not issues
in modde; they are recorded because they explain differences from published results.
The audit of the 0.0.4 code (KI-1 to KI-47, all resolved in 1.0) is archived in
[archive/KNOWN_ISSUES_0.0.4.md](archive/KNOWN_ISSUES_0.0.4.md). New entries continue the numbering.

| ID | Finding | Effect | Source |
|----|---------|--------|--------|
| KI-48 | Tanabe's L-SHADE code (CEC2014) archives the successful **trial vector**, not the replaced parent: the child is copied into the population before the archive insertion. jSO fixes it. modde follows the paper by default (parents); `archive_content="TRIALS"` gives the code's behaviour (D-D15). In that code a terminal CR memory slot also does not stay terminal (the slot is reset to 0 before the update). | Explains modde's later mid-run convergence vs. the published L-SHADE data; with the trial-vector archive the reference reproduces the published runs (3 of 420 checkpoint cells differ). See validation_results.md §4, D-D15. | `LSHADE_CEC2014/lshade.cc:171-187, 199-221` (CEC2014 archive) |
| KI-49 | CEC2017 F9 (Levy): the optimum is at `o + M⁻¹·1`, not at the shift `o`. The official code's `%Lf` data reads are only correct where `long double = double`. | Relevant for anyone wrapping the CEC2017 code (optimum location, Linux builds). | official `cec17_test_func.cpp` |
| KI-50 | The original codes of L-SHADE (CEC 2014), iL-SHADE (CEC 2016) and jSO (CEC 2017) redraw a non-positive F from the **same** memory slot, and their terminal CR value is the number −1, which is not sticky and, in iL-SHADE/jSO, is averaged with the old slot value (`(−1 + old)/2`). The SHADE/L-SHADE papers suggest a new slot per redraw and a terminal value that stays terminal. modde follows the papers by default; `shade_F_redraw="SAME_SLOT"` and `memory_terminal_CR="NUMERIC"` give the codes' behaviour (used by the `iL-SHADE` and `jSO` presets). | Changes the distribution of F when many draws are ≤ 0 (small memory values), and how quickly CR recovers after a terminal update. | `LSHADE_CEC2014/lshade.cc:109-125`; iL-SHADE and jSO `lshade.cc` (sampling and memory update) |
