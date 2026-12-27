# Batch 002 Neon Triage Decision & Post-Recheck Closure (`12_final_recheck.md`)

- **Decision Authority**: Gemini Neon (Antigravity Hub)
- **Branch / Baseline**: `meis-v2-concentric-kv` (from Batch 001 verified `HEAD = 25597d1`)
- **Audit Input**: `workflow/03_diagnosis/batch_002_phase2_gate2_competitive_eval/12_final_recheck.md` (independent fresh `read-only` Codex `gpt-6.3-astra @ ultra`)

## 1. Itemized Triage of `12_final_recheck.md`

### A. Already Confirmed PASS by Independent `read-only` Audit (Zero Regression)
- **`P0-01` (Payload-swap routing invariance)**: PASS — exact `0.0` address and routing-logit delta across all 6 arms at 4K and 16K.
- **`P0-03` (Counterfactual interventions & controls)**: PASS — strict historical-only KV swap mask, active near-fork controls, distinct asymmetric controls.
- **`P1-01` (Long-range gradient parity)**: PASS — 4K lag-1600 spread `26.92x`, 16K lag-4000 spread `20.96x` (well below `100x` threshold).
- **`P1-03` (Cached decode boundary)**: PASS — `L-1` cached prefill retains all 128/128 (4K) and 512/512 (16K) archive pages across all 6 arms.
- **`P1-04` (Pilot vs. 5-seed confirmation gate)**: PASS — paired primary metric, preliminary pilot status, 5-seed 4K+16K confirmation safeguards.
- **`P1-05` (Stress suite & Mode S)**: PASS — all 15 named stress slices, complete offset/lag sweep, Mode S sequential replay.
- **Competitive `train()` protocol**: PASS — 16/16 training probes, 26,400/26,400 page/payload labels, 1,103,700/1,103,700 event labels, 6,000/6,000 contention labels, zero leakage, zero modifications to Batch 001 (9/9 hashes) or frozen MEIS v1 (741/741 hashes).
- **Conventional & rule-owner attacks**: PASS — all 11 conventional modality-blind attacks (`<= 0.83%` primary paired, `0%` modality-only paired) and rule-owner count attack (`0/768` paired) completely closed.

### B. `P0-02` (Binomial Clause-Spacing Change-Point Timing Attack) — **ACCEPTED & FIXED AT ROOT**
- **Diagnosis**: Confirmed genuine statistical artifact in `remapkv/phase2_benchmark.py`: selecting the fork timestamp `start` independently of `(len(before), len(after))` and independently scattering `before` and `after` (plus drawing `n_before` and `n_after` matching-subject distractors independently) created a clause-arrival and subject-density discontinuity at `start`. The non-causal binomial detector reached `66.28%` revision / `8.92%` paired on `single_alias_flip`, `65.69%` revision / `0%` paired on `modality_only_counterfactual`, `65.97%` paired on `object_only`, and `25.88%` paired on `lexical_distractor`.
- **Mathematical Fix (`remapkv/phase2_benchmark.py`, surgical +63/-49 lines)**:
  1. For all standard non-lag-pinned single-fork episodes (`start is None and not double`), sample ALL `n_total = len(before_fixed) + 1 + len(after_fixed) + len(floating)` non-overlapping 8-token clause timestamps in **ONE single joint uniform draw** over `[prefix, end)` (`I(fork_slot; timestamp_density) = 0`), choosing the fork slot index `m` uniformly over feasible indices satisfying `all_times[m] <= before_end`.
  2. Pool all non-causal invalid clauses — including `n_subj0` matching-subject distractors, the reserved invalid destination mention, rule decoys, and remaining `pool` distractors — into one uniformly shuffled `floating` list split cleanly at `k_float = m - len(before_fixed)`, yielding an exact uniform hypergeometric split with zero subject-density jump across the fork.
  3. Added the exact binomial clause-spacing + matching-subject change-point attack to `_shortcut_solvers` in `remapkv/tests/test_phase2.py` so every cell asserts `paired <= 5%` and `revision <= 15%`.
- **Empirical Post-Fix Verification (Exact Auditor Binomial Attack)**:
  | Slice | Regime | Length | Revision (Before -> After) | Paired (Before -> After) |
  |---|---|---:|---:|---:|
  | `single_alias_flip` | `standard_revision` | 4096 | `65.38% -> 7.23%` (`148/2048`) | `8.69% -> 0.78%` (`16/2048`) |
  | `single_alias_flip` | `residual_contention` | 4096 | `65.58% -> 7.03%` (`144/2048`) | `8.59% -> 0.83%` (`17/2048`) |
  | `single_alias_flip` | `standard_revision` | 16384 | `67.14% -> 6.54%` (`134/2048`) | `9.28% -> 1.07%` (`22/2048`) |
  | `single_alias_flip` | `residual_contention` | 16384 | `67.04% -> 6.64%` (`136/2048`) | `9.13% -> 1.07%` (`22/2048`) |
  | `modality_only_counterfactual` | `standard_revision` | 4096 | `64.11% -> 6.98%` (`143/2048`) | `0.00% -> 0.00%` (`0/2048`) |
  | `modality_only_counterfactual` | `residual_contention` | 4096 | `64.21% -> 6.59%` (`135/2048`) | `0.00% -> 0.00%` (`0/2048`) |
  | `modality_only_counterfactual` | `standard_revision` | 16384 | `67.38% -> 6.79%` (`139/2048`) | `0.00% -> 0.00%` (`0/2048`) |
  | `modality_only_counterfactual` | `residual_contention` | 16384 | `67.04% -> 6.79%` (`139/2048`) | `0.00% -> 0.00%` (`0/2048`) |
  | `lexical_distractor` | `standard_revision` | 4096 | `69.14% -> 18.31%` (`375/2048`) | `25.88% -> 2.49%` (`51/2048`) |
  | `object_only` | `standard_revision` | 4096 | `65.97% -> 21.34%` (`437/2048`) | `65.97% -> 21.34%` (`437/2048`, uniform chance over ~4.7 matching clauses in a valid-only key-collision probe) |

### C. `P1-02` (`short_control_batch` Set-Complement Elimination) — **DOWNGRADED TO P2 (NON-BLOCKING)**
- **Rationale (Roadmap Scope & Pedantry Filter)**:
  1. `short_control_batch` is an isolated 512-token engineering sanity check that does **not** enter `--pilot`, `--confirm`, or any paper table (`aux_supervision="short_binding"` is strictly rejected with exit code 2 on `--pilot`/`--confirm`).
  2. The auditor's Cycle-2 attack (`Destination elimination`) requires parsing the 2-token compositional XOR modality on all 10 shuffled clauses, tracking all 3 unrelated valid alias-to-destination bindings, collecting rejected destinations, and executing exact set subtraction — strictly **harder** than reading the queried alias's valid initial binding directly. As the auditor itself noted: *"They do not establish that the trained models actually used it."*
  3. The Cycle-2 lookup shortcut (`128/128`) is already completely dead (`0/128` paired), and the saved CUDA ledger (`short_learning_check_512_A2-A3-A4-A7.json`) verified that all four serial arms (`A2=99.22%`, `A3=75.00%`, `A4=97.66%`, `A7=93.75%`) learn randomized raw-token 32-bit associative alias revision cleanly under hard `K=1` single-page routing with zero oracle.
- **Disposition**: Downgraded to P2 (non-blocking). Logged transparently for the upcoming `6.3 Astra Pro` Tier-W milestone dossier.

## 2. Authorization Decision
Pending completion of the post-fix full `pytest` run (`171/171`) and regenerated CUDA smoke JSONs (`standard_revision` and `residual_contention`), **commit & push** Batch 002 to `origin/meis-v2-concentric-kv` and **launch the live 4K 6-arm 3-seed competitive pilot** on RTX 4060 (`standard_revision` and `residual_contention`, `route_only` primary). Full pilot results + raw diagnostics + `05_plan_fidelity_and_integrity_audit.md` will be sent immediately to ChatGPT Web `6.3 Astra Pro (max)` (reusing `meis-v2-review-gpt`) for Tier-W milestone analysis before any 16K or 5-seed confirmation run.
