Please respond strictly in **English**.

# Tier-L Forensic Read-Only Audit — MEIS v3 Task-2 Open-Domain Routing (`Candidate D + A + Final-Token Replay`), R6 Parity & State Control

You are an independent **read-only** forensic auditor (`gpt-6.3-astra @ ultra`). Do NOT edit any files and do NOT run CUDA/pytest/Qwen locally. Inspect the exact source code of all 6 new/modified files:
1. `hegelkv/sota_bench/sparse_qwen.py` (check `git diff -- hegelkv/sota_bench/sparse_qwen.py`)
2. `hegelkv/sota_bench/open_domain_policy.py`
3. `hegelkv/sota_bench/replay_engine.py`
4. `hegelkv/sota_bench/run_t5_matrix.py`
5. `hegelkv/sota_bench/aggregate_t5_matrix.py`
6. `hegelkv/tests/test_t5_open_domain.py`

Cross-check against `workflow/01_v3_hegel_kv/attachments_turn5/MEIS_T5_Relay.md` and `MEIS_T5_matrix.json`.

## Mandatory Audit Checklist (Report File:Line Evidence!)
1. **Frozen Boundaries**: Confirm `git diff 6b63f81 -- remapkv/ hegelkv/interface.py hegelkv/__init__.py hegelkv/modules/` and `git diff -- hegelkv/sota_bench/datasets.py hegelkv/sota_bench/metrics.py hegelkv/sota_bench/run_sota_eval.py hegelkv/r6_qwen_adapter.py hegelkv/tests/test_sota_bench.py` are empty.
2. **Annotation-Blind Policy / Zero Leakage**:
   - Confirm `open_domain_policy.py` NEVER accesses `question_id`, `gold_answer`, `evidence_spans`, `latest_evidence_pages`, `earlier_evidence_pages`, `answer_session_ids`, `has_answer`, `raw_r6_pair` gold fields, or packing provenance.
   - Confirm `extract_raw_question` strips trailing wrapper instructions (`"most up-to-date"`) so `classify_temporal_role` reads ONLY the true question.
   - Confirm IDF is computed strictly over visible chronological history (no future peeking), and no LongMemEval-specific entity/answer lexicons were hardcoded.
   - Confirm oracle controls (`Oold`, `Onear`, `Orand`) and `eval_token_masks` live strictly outside `open_domain_policy.py` and never trigger replay or share state with deployable arms.
3. **Final-Prompt-Token Replay & Exact RoPE/Cache Alignment**:
   - Verify `prompt_kv` excludes ONLY the final row (`:-1`), NOT double-appending the final token or dropping earlier tokens.
   - Verify replay feeds `question_ids[-1:]` at exact absolute position `state.prefix_len + len(question_ids) - 1`, with `d=0`, and emits the replayed first token BEFORE greedy decoding the remaining tokens.
   - Verify `t1_aligned` uses `S`'s first token cleanly without leaking `S` state into the arm's actual trajectory.
   - Verify zero prefill exclusion (`excluded_pages=None`) for all deployable arms (`S, A, D, R0, RC, RD, RX, Q, QD`).
4. **Exact Budget, Deduplication, Zero-Gate Identity & Decode-Only First-Token Lock**:
   - Verify every arm outputs exact `min(K, n_eligible)` unique valid eligible remote page IDs.
   - Verify `build_arm_A_pages`, `build_arm_D_pages`, and replay arms hit exact `S` identity when `not activated`.
   - Verify `RX` swaps old/new role assignments cleanly while preserving pair, trigger, `g`, and `K`.
   - Verify `RC` uses `2:2` split and zero soft suppression.
   - Verify `QD` operates strictly on depth-0 reachable leaves of `Quest-HierTree` on decode steps only (no hidden full-archive scan).
5. **FP32 Attention-Mass Reduction & Non-Saturating 96-Head Telemetry**:
   - Verify post-softmax mass is computed in FP32 BEFORE multiplying by `V`, keeping sink/local/online tokens in the softmax normalizer.
   - Verify layers `20..27 × heads 0..11` are macro-averaged per item (never treated as independent samples in tests).
   - Check memory safety at 16K (no `[1, 16384, D]` hidden tensors retained; no `[1, H, Q, T]` attention history retained; SM75 chunked prefill path intact).
6. **R6 Parity (`r6_parity`) & Deterministic State Control (`r6_state_control`)**:
   - Verify `r6_parity` reuses ONE `PrefixState` per world on the same GPU/backend and checks `code_score_mismatch_worlds == []` when `forced_pages` match.
   - Verify `r6_state_control` parses ONLY redacted public registry + public operative notice + redacted vault→page directory (zero gold pages, zero payload digits!), checks neutral and swapped notice controls, and charges bytes & parse ops honestly.
7. **Aggregator Statistics (`aggregate_t5_matrix.py`)**:
   - Verify exact two-sided McNemar, 10,000-rep question-level paired bootstrap (`seed=41028`), zero silent drops of missing shards/NaNs, and exact Go/No-Go gate logic matching `MEIS_T5_Relay.md` §4.

## Output Format
Classify every finding as **P0** (leakage, broken math/replay/RoPE, budget violation, silent crash, or wrong metric), **P1** (substantive bug/edge case/memory risk), or **P2** (minor style/nit). End with an explicit single line:
`VERDICT: PASS_P0_ZERO` or `VERDICT: FAIL_P0_<count>`.
