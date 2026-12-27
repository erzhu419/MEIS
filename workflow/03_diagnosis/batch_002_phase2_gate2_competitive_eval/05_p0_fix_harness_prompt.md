# Neon Surgical Harness Prompt — Batch 002 Cycle-1 Remediation (All 3 P0s + 5 P1s Before Live Pilot)

Please respond entirely in **English**.

## Mission
Fix ALL three P0 findings (`P0-01`, `P0-02`, `P0-03`) and ALL five P1 findings (`P1-01` through `P1-05`) identified by `workflow/03_diagnosis/batch_002_phase2_gate2_competitive_eval/02_codex_audit.md` cleanly and permanently so our Phase II 6-arm competitive benchmark is 100% shortcut-free, fair to `A2 laNSA` and `A7`, and causally identifying!

### Strict File Whitelist
- Allowed edits: ONLY `remapkv/phase2_benchmark.py`, `remapkv/phase2_models.py`, `remapkv/phase2_experiment.py`, `remapkv/tests/test_phase2.py`, and smoke/positive-control JSONs in `remapkv/runs/phase2_gate2/`.
- STRICTLY FORBIDDEN: Zero edits to Batch 001 core/tests (`core.py`, `benchmark.py`, `phase1_experiment.py`, `test_gate0_math.py`, `test_benchmark_phase1.py`), frozen MEIS v1 files, `md/`, `reviews/`, or `workflow/`.
- HOLD Guard: Zero HOLD components (`A5/A6`, Quest, 4-branch fusion, fetch-skipping, Option B, Regime 2).

---

## Exact Surgical Fixes

### 1. Fix `P0-01` (Exact Payload-Independence of Archive Addresses `a_b` Across ALL 6 Arms)
- In `remapkv/phase2_models.py`:
  - Compute `archive.addresses` (`a_b`) from an **explicitly payload-masked archive prefix embedding** (mask out ALL payload byte token IDs `256..511` to `PAD = 0` before computing `a_b`, AND do NOT feed Block-1's cross-page contextual/recurrent hidden states containing earlier payload bytes into `a_b`! Specifically, compute `a_b` via a small page-local encoder/MLP over ONLY the non-payload tokens of page `b` — or masked embedding + page-local conv/pooling — so every page address `a_b` is strictly a function of ONLY page `b`'s non-payload tokens!).
  - Keep full payload byte tokens intact in `archive.values` (`V`) and `archive.keys` (`K_sem`) so the selected page's 4 payload bytes are copied accurately during remote fine attention!
  - Also mask payload byte token IDs (`256..511`) out of Block 1's archive-prefix recurrent input (or start recurrent memory cleanly after the archive prefix — note the archive is immutable evidence, NOT binding updates!) so earlier archive payloads NEVER leak into routing logits `s_{t,b}` through `M`/`GDN`/`Slots` either!
  - **Regression test in `test_phase2.py`**: swap any 1 or all 4 payload bytes on any archive page and assert **exact `0.0` max absolute change (`torch.equal` or `< 1e-7`) in ALL `archive.addresses` AND ALL `route_logits` across ALL 6 arms `A0..A7`!**

### 2. Fix `P0-02` (Eliminate Clause-Order, Destination-Frequency, `RULE_OPEN`, and Revision-Only Metric Shortcuts)
- In `remapkv/phase2_benchmark.py`:
  1. **Randomize valid/invalid clause counts and ordering BEFORE and AFTER the fork**:
     - Do NOT put the fork at a fixed clause index (like the 11th clause) and do NOT make all post-fork clauses invalid!
     - Sample random counts of invalid (XOR-negated) clauses both before and after the fork, AND sample random valid revisions of *unrelated non-queried* aliases after the fork!
  2. **Balance destination record-ID mention frequencies across `old`, `new`, and distractor pages in BOTH worlds**:
     - Ensure `old`, `new`, and random distractor record IDs appear with matched mention counts across binding + distractor clauses in BOTH Control and Revision worlds so a frequency-counting heuristic achieves **near-chance (`<= 15%`)** accuracy!
  3. **Add `modality_only_counterfactual` pairs**:
     - Identical archive, identical subject `MIRA`, identical destination `REC_new` at the fork — differing **ONLY** in the 2-token XOR modality (`Control` = invalid XOR modality `(POS, NEG)/(NEG, POS)`, `Revision` = valid XOR modality `(POS, POS)/(NEG, NEG)`)!
     - Any modality-blind solver gets **0% paired accuracy** on `modality_only_counterfactual`!
  4. **Fix `RULE_OPEN` 1-token spoiler**:
     - Emit `RULE_OPEN` in **BOTH** valid rule assertions (valid XOR modality) AND invalid/quoted/hypothetical rule clauses (invalid XOR modality) so `RULE_OPEN` has zero positive correlation with `event_label`!
  5. **Score Gate 2 on Paired Counterfactual Accuracy (`paired_both_correct`)**:
     - In `remapkv/phase2_experiment.py`, make **`paired_both_correct`** (exact 32-bit payload match in BOTH Control AND Revision worlds!) the primary Gate 2 accuracy metric (still reporting `payload_exact_accuracy` and `control_payload_accuracy` alongside it!), so asymmetric shortcuts (99% revision / 0% control) get **0%**!
  6. **Strict Anti-Shortcut Unit Tests in `test_phase2.py`**:
     - Implement BOTH the auditor's **modality-blind last-write solver** AND the **destination-frequency solver** inside `test_phase2.py` and assert BOTH fail decisively (`< 50%` paired accuracy on primary + `< 5%` paired on `modality_only_counterfactual` + frequency heuristic `< 20%` on revision target)!

### 3. Fix `P0-03` (Clean Historical-KV vs. Current-Token-KV Separation + Non-Vacuous Positive Controls)
- In `remapkv/phase2_models.py`:
  - In `swap_post_fork_kv`, strictly swap ONLY **historical post-fork KV strictly preceding the query position** (`fork <= pos < query_pos`), NEVER swapping the current query token's own self-KV!
  - Return exact `intervention_input_l2_diff` (L2 norm between host and swapped tensor for each intervention: `swap_recurrent_state`, `swap_post_fork_kv`, `swap_address_correction`) so vacuous vs. active interventions are explicitly reported in every JSON ledger!
- In `remapkv/phase2_experiment.py` & `test_phase2.py`:
  - Include two explicit intervention positive controls in evaluation & tests:
    1. **Near-fork commitment control** (fork placed inside `local_window`, `lag = 32`), verifying `swap_post_fork_kv` actively changes historical KV (`l2_diff > 0`) and distinguishes local-KV commitment from recurrent state;
    2. **Asymmetric-probe control** (host and donor queries ask different aliases), verifying `swap_recurrent_state` and `swap_address_correction` produce distinct, non-degenerate causal effects!

### 4. Fix `P1-01` (Eliminate Long-Range Gradient Vanishing Handicap on `A2 laNSA` & `A7 Slot Resolver`!)
- Root cause found by auditor: at 16K (lag ~4,000), `A2`'s gradient norm vanished to `6.5e-20` (because `log_rate` in `[-6, 0]` gave decay `0.50`/token!) and `A7`'s vanished to `4.8e-21` (because `sigmoid(0)/32 = 0.0156` overwrote slots every token!).
- **Required Fix in `remapkv/phase2_models.py`**:
  - For **`A2` (`laNSA` GDN)** (and `A1` parallel GDN): initialize `log_rate` to standard Mamba2/GDN long-horizon retention (e.g., `log_rate` uniform in `[-11.0, -7.0]` and decay projection bias so initial per-token retention $a_t \in [0.9985, 0.99995]$, giving $a_t^{4000} \in [0.002, 0.82]$ across heads — multi-scale slow-to-medium heads!). Also optionally initialize `write` bias slightly negative (e.g., `-2.0`) so filler tokens don't instantly wash out early bindings!
  - For **`A7` (`slot_resolver`)**: initialize `write` linear bias to `-4.5` (so initial write weight per filler token is `sigmoid(-4.5)/32 ≈ 3.4e-4`, giving $(1 - 3.4\times 10^{-4})^{4000} \approx 0.25$ healthy long-range retention across 4K–16K tokens!).
  - **Regression test in `test_phase2.py`**: Measure initial gradient norms at the edited clause's record-ID token on a 4K AND 16K sequence (`lag >= 3000`) across `A2`, `A3`, `A4`, `A7` and assert ALL FOUR have healthy non-vanishing gradient norm **`>= 1e-7`** (within ~2 orders of magnitude of each other — ZERO 15-order-of-magnitude strawman handicap!!).

### 5. Fix `P1-02`, `P1-03`, `P1-04`, & `P1-05`
- **`P1-02` (Oracle-Page Copying Positive Control + Differentiable Soft-to-Hard Verification)**:
  - Add an explicit `--oracle-copy-check` mode (and fast test) where Block 2's remote reader uses the gold archive page to verify our 2-Block architecture genuinely learns exact 4-byte (32-bit) copying to **`>= 95%` exact 32-bit accuracy** cleanly on CUDA in a short run (`<= 150–250` steps)!
  - Also verify a fast **short-sequence (512–1024 tok) positive-control training run** across `A2`, `A3`, `A4`, `A7` confirming that end-to-end routing + 4-byte copying genuinely learns (`> 70%` paired accuracy on short context!) before we spend GPU time on 4K/16K!
- **`P1-03` (Archive Boundary Inference in Cached Prefill)**:
  - Fix `Phase2Model.prefill` / `_run` so `num_pages` is NEVER silently truncated via `len(prefix) // (2 * page_size)` when prefilling `L - 1` tokens! Require explicit `num_pages` (or compute from explicit `archive_tokens` metadata / `seq_len` config) and add a regression test prefilling `L - 1` tokens and verifying all `128/128` (4K) and `512/512` (16K) pages are retained!
- **`P1-04` (Strict Separation of Exploratory Pilot vs. Formal 5-Seed Confirmation in `gate2()`)**:
  - Update `gate2()` in `phase2_experiment.py` so:
    - 3 seeds / `< 2048` pairs or missing prior 4K pass can ONLY report `PILOT_3SEED_PRELIMINARY` (NEVER formal `PASS_16K` or formal `STOP`!);
    - Formal `GATE2_CONFIRMED_PASS` / `GATE2_CONFIRMED_STOP` strictly requires `>= 5` seeds, `>= 2048` fresh pairs, AND both 4K + 16K confirmation (with paired 95% CI across seeds!).
- **`P1-05` (Complete Phase-II Stress Slice Coverage)**:
  - Add the remaining preregistered stress slices to `phase2_benchmark.py` & `phase2_experiment.py`: `modality_only_counterfactual`, `two_hop_chain`, `correlated_keys`, `global_rule_plus_local_churn`, `offset_and_lag_sweep`, `ood_templates`, and object-only binding-stability pairs (for measuring same-binding vs. different-binding key cosine cleanly!).

---

## Mandatory Verification Before Returning
1. Run FULL pytest suite: `/usr/bin/python3 -m pytest remapkv/tests/ -v` (ALL Batch 001 + updated Batch 002 tests MUST pass, including payload-swap invariance across all 6 arms, modality-blind & frequency solver failure tests, 16K gradient-parity check across `A2/A3/A4/A7`, `L - 1` prefill page count, and intervention separation tests!).
2. Run CUDA `--oracle-copy-check` positive control verifying exact 32-bit copying learns cleanly (`>= 95%` exact payload accuracy!).
3. Run fast CUDA smoke on both regimes:
   - `/usr/bin/python3 -m remapkv.phase2_experiment --smoke --regime standard_revision --device cuda`
   - `/usr/bin/python3 -m remapkv.phase2_experiment --smoke --regime residual_contention --device cuda`
4. Verify `git diff --exit-code 25597d1 -- remapkv/core.py remapkv/benchmark.py remapkv/phase1_experiment.py remapkv/tests/test_gate0_math.py remapkv/tests/test_benchmark_phase1.py` is clean and ZERO frozen v1 files changed.
5. Report exact pytest count, payload-swap invariance max diff, modality-blind/frequency solver accuracies, 16K gradient norms for `A2/A3/A4/A7`, and oracle-copying positive control accuracy!
