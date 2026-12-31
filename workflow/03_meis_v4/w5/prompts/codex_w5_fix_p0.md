You are Codex (`gpt-6.3-astra @ ultra`) applying the **targeted Tier-L Pass 1 P0 fix** (plus 3 tiny P1 fixes) for **MEIS v4 Wave 5**.
Respond in concise **English**.

### Repository & Worktree
- Working directory: `/home/erzhu419/mine_code/MEIS/.meis_v4_wt`
- Base commit: `4bf76e5` (branch `meis-v4-deep-exploration`)
- Audit report: `workflow/03_meis_v4/w5/reports/tierL_wave5_audit.md`

### Strict File Whitelist (ONLY edit these files)
1. `hegelkv/v4/w5/postings.py`
2. `hegelkv/v4/w5/run_t9c_bright.py`
3. `hegelkv/v4/w5/run_t9a_sparse.py`
4. `hegelkv/v4/w5/run_t9b_serving.py`
5. `workflow/03_meis_v4/w5/aggregate_wave5.py`
6. `tests/v4/w5/test_w5_postings.py`
7. `tests/v4/w5/test_w5_t9c_agg.py`
8. `tests/v4/w5/test_w5_t9b.py` (only if updating assertion for unchecked `payload_perm_route_changes=None`)

### Hard Boundaries
- **DO NOT** modify ANY file outside the whitelist (0 diff vs `744ff24` on mainline; 0 diff vs `4bf76e5` on `hegelkv/v4/{w3,w4}/` and `w4/aggregate_wave4.py`).
- Keep changes minimal and surgical — no refactors!

### Exact Fixes Required

#### P0 (BLOCKING) — BRIGHT lexical gate & A3 BM25 distribution mismatch (`postings.py:108-111`, `run_t9c_bright.py:92-103,223-227,236-252`)
Root cause confirmed on BRIGHT Robotics (61,961 docs, real Qwen tokenizer, 49/749 queries discrepant, Query 13 flipped `p=4/32 Weak/E2` -> `p=2/32 Strong/No-E2`, Query 88 wrong peak `70979` vs `16410`):
- In `postings.py`, `_word_units` matched `<[^\s>]+>` and ran `_is_content_term("<vector>")`, which returned `False` (because W4's `_is_content_term` rejects strings starting with `<` and ending with `>`), discarding ALL subword tokens of ordinary angle-bracketed content terms (`<vector>`, `<div>`, etc.)! Meanwhile `run_t9c_bright.py`'s `_rank` filtered per-token via `_is_content_term(tokenizer.decode([t]))`, which retained those subword tokens.

Surgical fix:
1. In `hegelkv/v4/w5/postings.py`:
   - Update `_word_units(ids, tokenizer, content_only)` so that the retained token set EXACTLY matches A3's content token filter (i.e., when `content_only=True`, keep every token `t` for which `_is_content_term(pieces[t])` is `True`, and exclude genuine special tokens from `tokenizer.all_special_ids` if present — NEVER discard an A3-retained token just because its assembled word is wrapped in `<...>`!).
   - Assign every retained A3 token to its enclosing normalized word (for ordinary angle-bracketed spans like `<vector>`, normalize with `word.strip("<>").casefold()` or keep the regex word so it forms a single word unit, and if a retained A3 token somehow wasn't covered by any regex match, assign it `pieces[t].strip().casefold()` so the union of `units.keys()` equals the EXACT retained A3 token set!).
   - Add a tiny helper `content_token_weights(ids, tokenizer, *, content_only=True) -> dict[int, float]` (or return `(weights, units)`) used by both `_gate` and `_rank` in `run_t9c_bright.py` — excluding only genuine wrappers / special tokens (`all_special_ids`).
2. In `hegelkv/v4/w5/run_t9c_bright.py`:
   - Derive BOTH `_gate` contributions AND `_rank` lexical BM25 scores from **one single A3 token-weight map** per query.
   - Verify (in `_gate` when `lexical` is passed, or directly via unit-level accumulation + assertion) that for every touched eligible page, `sum_w word_contrib[w][p]` equals `lexical[p]` within `1e-9` (and matches `top_page` peak)!
3. Add a regression test in `tests/v4/w5/test_w5_postings.py` and `tests/v4/w5/test_w5_t9c_agg.py` with ordinary angle-bracketed query terms (e.g. `"compare <vector> and <matrix> operations"`) proving:
   - `_word_units` retains the exact same token set as A3 `weights`;
   - per-page sum of gate contributions equals `lexical[p]` to `< 1e-12` on every eligible page (no discrepancy!).

#### Tiny Surgical P1 Fixes
1. `hegelkv/v4/w5/run_t9a_sparse.py`:
   - Line ~98-99: default `args.seed = c.CONFIRM_SEED` for `PLACEMENT` OR `(args.suite == "longmemeval_ku" and args.stage.startswith("confirm"))`.
   - Line ~409 & ~440: include `"S2"` in the `exact=True` set (`arm in ("S0", "S2", "S3")`) so `S2` preserves W4 `A3` exact zero-score physical selection order!
2. `hegelkv/v4/w5/run_t9b_serving.py`:
   - Line ~609-622: set `payload_perm_route_changes = 0` ONLY for checked rows (`index < checks`); set `payload_perm_route_changes = None` for unchecked rows (`index >= checks`), and compute report-level `payload_perm_route_changes = sum(r["payload_perm_route_changes"] for r in report["rows"] if r["payload_perm_route_changes"] is not None)` (plus `perm_checked_worlds` count).
3. `workflow/03_meis_v4/w5/aggregate_wave5.py`:
   - Inspect lines ~200-230 and ~430-450: ensure partial latency panels (e.g. missing 16K or missing items / `n == 0` / incomplete `strong + weak` or missing required lengths) return `"PENDING"` instead of `"PASS"`.

### Verification
Run and confirm ALL pass:
1. `/home/erzhu419/.local/bin/pytest tests/v4/w5/test_w5_postings.py tests/v4/w5/test_w5_t9c_agg.py tests/v4/w5/test_w5_t9b.py tests/v4/w5/test_w5_t9a.py -q`
2. If you have access to `/home/erzhu419/datasets/bright_se` and Qwen tokenizer locally, verify 0/749 token-set discrepancies between gate and A3 BM25 across ALL 7 BRIGHT domains (takes ~2s with tokenizer only!).
3. Report exact diff summary (`git diff --stat`). Do NOT commit or push.
