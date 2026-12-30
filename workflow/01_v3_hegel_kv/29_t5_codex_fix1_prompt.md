Please respond strictly in **English**.

# Surgical Repair Cycle 1 — Fix ALL 4 Tier-L P0 Findings (+ High-Value P1-4, P1-5, P1-6)

Read `workflow/01_v3_hegel_kv/29_tierL_t5_audit.md` in full first. Fix every P0 finding and the listed P1 items cleanly inside the EXACT same 6-file whitelist (`hegelkv/sota_bench/sparse_qwen.py`, `open_domain_policy.py`, `replay_engine.py`, `run_t5_matrix.py`, `aggregate_t5_matrix.py`, `hegelkv/tests/test_t5_open_domain.py`). Keep ALL frozen boundaries (`remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `datasets.py`, `metrics.py`, `run_sota_eval.py`, `r6_qwen_adapter.py`, `test_sota_bench.py`) at **0 diff**. Do NOT run CUDA/pytest/Qwen locally (`python3 -m py_compile` only).

## Mandatory P0 Fixes (With Exact Regression Tests!)

1. **P0-1 — LongMemEval nested-parenthesis timestamp wrapper (`open_domain_policy.py`)**:
   - In `extract_raw_question`, fix the leading header regex so it matches timestamps containing nested parentheses like `Question (as of 2023/04/10 (Mon) 23:07): What is my rent now?` (e.g., match balanced one-level nested parens `\([^()]*(?:\([^()]*\)[^()]*)*\)` or strip up to the closing `):` before the question body!).
   - Verify token span `(q_lo, q_hi)` excludes the full timestamp wrapper cleanly.
   - Add regression test in `test_t5_open_domain.py` asserting that `Question (as of 2023/04/10 (Mon) 23:07): What is my rent now?` classifies as `"current"`, `"... What was my rent before?"` classifies as `"previous"`, and `"What did I originally pay?"` classifies as `"initial"`, with `"as of 2023"` completely absent from the extracted raw question.

2. **P0-2 — Causal segmentation mode selection (`open_domain_policy.py`)**:
   - Eliminate whole-document lookahead when deciding dialogue-marker mode vs prose fallback! Parse sequentially in strict chronological order (line-by-line / block-by-block): before the first dialogue marker (`[Session ...]`, `User:`, `Assistant:`) is seen, treat prose paragraphs causally on their own; once a dialogue marker is encountered at position `t`, switch to dialogue-turn parsing ONLY for positions `>= t` without ever retroactively re-segmenting or deleting already-emitted earlier assertions!
   - Add regression test in `test_t5_open_domain.py` asserting that `My rent is $100.\n\nNote: I moved.` and `My rent is $100.\n\nUser: I moved.` produce **bitwise identical** earlier unit spans, `can_write` flags, and slot/assertion records for the first assertion!

3. **P0-3 — Multi-version `initial` vs `previous` evidence metrics (`replay_engine.py`, `aggregate_t5_matrix.py`)**:
   - Never credit the union `earlier_evidence_pages` as exact single-version ground truth for `initial` or `previous` when there are `>= 2` earlier evidence versions (i.e. `3+` total versions)!
   - In `replay_engine.py`, check how many distinct earlier evidence versions/sessions exist (note: `LongMemEvalItem` gives `earlier_evidence_pages` as a union and `evidence_spans` per evidence session; `len(evidence_spans) == 2` means exact 1 earlier version, while `len(evidence_spans) >= 3` means multiple earlier versions!). Whenever `role in ("initial", "previous")` and there are `>= 3` evidence sessions/versions where the loader does not distinguish `initial` vs `previous` pages separately, mark exact role-conditioned `attn_margin_role` / requested-version recall as `None` (undefined — counted cleanly in `n_undefined_role_margin`, NOT falsely crediting the union!). Keep `attn_margin_current` (`m_N - m_O`) always defined for binary `latest` vs `earlier` diagnostics (clearly labeled as binary latest-vs-earlier-union).
   - Add regression test in `test_t5_open_domain.py` testing a 3-session fixture (`A -> B -> C`) where attention mass `0.8` hits only `B` and `0.0` hits `A`/`C`: verify `initial` role margin/recall is reported as `None`/undefined (never `+0.8`!).

4. **P0-4 — Temporal attribution gate requires independent roles + `>= 10` defined paired margins (`aggregate_t5_matrix.py`)**:
   - In `_decision()` / attribution logic:
     - Require BOTH `--roles-json` (independent non-detector role labels) to be supplied AND `n_defined_current_margins >= 10` (count items with a finite defined paired margin between `RD` and `R0`, NOT merely `activated == True`!) before `temporal_attribution` can ever be `True`.
     - If `--roles-json` is omitted, set `temporal_attribution = False` and `temporal_attribution_reason = "missing_independent_roles_json"` (still report descriptive detector-role metrics clearly labeled `provisional_detector_roles=True`).
     - If `n_defined_current_margins < 10`, set `temporal_attribution = False` and `mechanism_underpowered = True`.
   - Add regression test in `test_t5_open_domain.py` covering `(10 activated, 1 defined margin)` -> `temporal_attribution == False, mechanism_underpowered == True`, AND `(10 activated, 10 defined, no independent roles)` -> `temporal_attribution == False`.

## High-Value P1 Fixes (Clean, Minimal, Same Whitelist)
- **P1-4 (`sparse_qwen.py`)**: Include every `QuestTree` level's `k_min`, `k_max`, `page_ids`, and `PrefixState`'s `unit_l12`, `unit_l20`, `unit_valid` (when present) inside `prefix_digest(state)`.
- **P1-5 (`aggregate_t5_matrix.py`)**: Fail-closed validity gate: require `r6_parity` report status OK with `code_score_mismatch_worlds == []` and `parity_bound_ok == True`, and `r6_state_control` OK, whenever R6 reports are supplied/checked (never silently pass a failed R6 JSON!).
- **P1-6 (`replay_engine.py`)**: In `Oold`, if excluding earlier-only pages leaves fewer than `K` eligible pages, cap cleanly at `len(remaining_eligible)` (logging `oold_short_pool=True`) instead of crashing.
- **P2-1 (`aggregate_t5_matrix.py` / `replay_engine.py`)**: Document/label `QD` changed-slate fraction explicitly as `changed_slate_vs_S_frac` (and optionally also record `changed_slate_vs_Q_frac` if cheap).

*(Note on P1-1 / P1-2 / P1-3: briefly check P1-1 for any obvious 3-line safety fix — e.g. keeping latest-eligible pair tie-break and requiring non-pronoun referent check when pronoun antecedent is absent — without over-engineering or inventing answer lexicons! Leave P1-2/P1-3 explicitly disclosed as documented audit caveats.)*

## Verification Before Finishing
- Run `python3 -m py_compile` on all 6 files.
- Verify `git diff 6b63f81 -- remapkv/ hegelkv/interface.py hegelkv/__init__.py hegelkv/modules/` and `git diff -- hegelkv/sota_bench/datasets.py hegelkv/sota_bench/metrics.py hegelkv/sota_bench/run_sota_eval.py hegelkv/r6_qwen_adapter.py hegelkv/tests/test_sota_bench.py` are EMPTY.
- Return a concise English summary of every fix and the new test names (do NOT create any file outside the 6-file whitelist).
