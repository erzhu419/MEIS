You are Codex (`gpt-6.3-astra @ ultra`) running the **Tier-L Pass 2 DIFF-ONLY Verification** for **MEIS v4 Wave 5**.
Respond in concise **English**.

### Strict Scope (DIFF-ONLY — DO NOT launch a new greenfield red-team hunt!)
- Working directory: `/home/erzhu419/mine_code/MEIS/.meis_v4_wt`
- Prior Pass 1 report: `workflow/03_meis_v4/w5/reports/tierL_wave5_audit.md`
- Fix report: `workflow/03_meis_v4/w5/reports/codex_w5_fix_p0.md`
- Verify ONLY the Pass 1 P0 (`BRIGHT lexical gate vs A3 BM25 distribution mismatch` in `postings.py` & `run_t9c_bright.py`) and the 3 tiny P1 fixes (`run_t9a_sparse.py`, `run_t9b_serving.py`, `aggregate_wave5.py`).
- Verify zero regressions on protected boundaries (`0 diff` vs `744ff24` mainline; `0 diff` vs `4bf76e5` on `hegelkv/v4/{w3,w4}/` and `w4/aggregate_wave4.py`).
- Do NOT modify any files (read-only).

### Checklist
1. Confirm `_word_units` / `content_token_weights` in `hegelkv/v4/w5/postings.py` and `_gate` / `_rank` in `hegelkv/v4/w5/run_t9c_bright.py` now derive from ONE single A3 token-weight map, exclude only genuine special tokens/wrappers, and match per-page sums (`< 1e-9`) across angle-bracketed terms (re-run the BRIGHT Robotics Query 13 & Query 88 check and 749-query token-set discrepancy check if local Qwen tokenizer + BRIGHT parquet are available!).
2. Confirm the 3 tiny P1 fixes (`run_t9a_sparse.py` KU confirm seed default & `S2` exact zero-score order; `run_t9b_serving.py` unchecked `payload_perm_route_changes=None`; `aggregate_wave5.py` partial latency panel returns `PENDING`).
3. Confirm targeted regression tests pass.

### Output Format
- Start with explicit verdict line: **`VERDICT: PASS_P0_ZERO`** or **`VERDICT: BLOCK_P0`**.
- Provide exact verification numbers concisely.
