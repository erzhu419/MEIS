# Neon Surgical Harness Prompt — Stage 0A v3 Fail-Closed Gate & 3-Slot Anti-Shortcut Fix

Please read all instructions carefully and respond strictly in **English**.

## Objective
Resolve all remaining findings from `workflow/03_diagnosis/batch_006_r03_code/09_codex_regime2_v2_audit.md` (`P0`, `P1`, `P2`, and the rejected-tag inversion benchmark shortcut) in `remapkv/regime2/` with zero regressions to the passing `571/571` test suite and zero modifications outside the file whitelist.

## Strict File Whitelist (EDIT ONLY THESE 3 FILES)
1. `remapkv/regime2/stage0a_runner.py`
2. `remapkv/regime2/stage0a_benchmark.py`
3. `remapkv/tests/test_regime2_stage0.py`

### Forbidden Files (DO NOT TOUCH)
- `remapkv/regime2/rope_adapter.py` (already audited PASS — do not modify unless strictly impossible, and it is NOT needed here)
- `remapkv/phase2_benchmark.py` (frozen SHA-256 `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`)
- Any file outside the 3 whitelisted files above (no workflow docs, no MEIS v1 files, no other `remapkv` files).

---

## Exact Required Changes

### 1. P0 + P2 Fix — Fail-Closed `--merge-reports` & Verification/Settings Enforcement (`remapkv/regime2/stage0a_runner.py`)
Problem audited in `09_codex_regime2_v2_audit.md`:
- `_merge_reports()` called `evaluate_stage0a_gate(reports)` without enforcing shard-level `verified`, `verification`, or production 28-layer `settings`. As a result, merging 24 shards where all shards failed `sparse_headroom_ok` (yielding `verified=False`), had empty `verification=[]`, or used 4-layer `adapted_layers` still returned `gate.decision="GO"`.
- Missing shard metadata keys (e.g., `"settings"`, `"reports"`, `"verified"`, `"verification"`) raised raw `KeyError` instead of returning a structured `INVALID` gate payload.

Required implementation:
1. Define `PRODUCTION_SETTINGS`:
   ```python
   PRODUCTION_SETTINGS = dict(
       writer_layer=12,
       page_size=64,
       top_k=4,
       local_window=512,
       adapted_layers=list(range(28)),
   )
   ```
   Write a small helper `_normalize_settings(settings)` that validates `settings` is a `dict` and normalizes `adapted_layers` (`tuple` -> `list`) for exact comparison (also handle `local_window` being `512` OR a dict mapping `4096`/`16384` (int or str keys) to `512`).
2. Update `evaluate_stage0a_gate(reports, *, require_pilot_eligibility=True, verification=None, settings=None)`:
   - Preserve full backward compatibility when callers pass only `reports` (e.g., `evaluate_stage0a_gate(rows)`), while tightening checks whenever `verification` and/or `settings` are passed (which `_run()` and `_merge_reports()` MUST always pass!).
   - When `require_pilot_eligibility=True` and `settings is not None`:
     - Verify normalized `settings` matches `PRODUCTION_SETTINGS` (specifically `writer_layer == 12`, `page_size == 64`, `top_k == 4`, `adapted_layers == list(range(28))`, and `local_window == 512` or mapping `{4096: 512, 16384: 512}` / `{"4096": 512, "16384": 512}`). If not, return `_gate_failure("missing or non-production reader settings", "INVALID")`.
   - When `require_pilot_eligibility=True` and `verification is not None`:
     - `verification` MUST be a non-empty list/tuple of dicts. If empty or non-dict elements exist, return `_gate_failure("missing or empty verification records", "INVALID")`.
     - Map/group verification entries by `(seq_len, seed)` (requiring `type(v.get("seq_len")) is int` and `type(v.get("seed")) is int`). Every `(seq_len, seed)` pair present in `rows` MUST be covered by at least one verification entry (else `_gate_failure("missing verification coverage for pilot panels", "INVALID")`).
     - Validate every verification entry covering a pilot `(seq_len, seed)` (in fact validate ALL verification entries in `verification`):
       - Required implementation / protocol booleans: `prefix_kv_immutable is True`, `zero_adapter_equivalent is True`, `resource_parity is True`, `evidence_removed is True`, `oracle_eval_split == "test"`, and `eval_pairs == 1024`. Any failure here -> `_gate_failure(..., "INVALID")`.
       - Validate numeric `oracle_both_worlds_exact` and `sparse_frozen_both_worlds_exact` in `[0, 1]`, and cross-check that each verification entry's `oracle_both_worlds_exact` agrees (within `1e-12`) with the corresponding report rows for that `(seq_len, seed)`. Any mismatch or missing numeric -> `_gate_failure(..., "INVALID")`.
       - Validate diagnostic competence & headroom: `oracle_competent is True`, `oracle_both_worlds_exact >= 0.85`, `sparse_headroom_ok is True`, `sparse_frozen_both_worlds_exact <= 0.95 + 1e-12`, and `oracle_both_worlds_exact - sparse_frozen_both_worlds_exact + 1e-12 >= 0.05`. If ANY of these diagnostic competence/headroom checks fail (and implementation checks passed), return `_gate_failure(..., "DIAGNOSTICALLY_INADEQUATE")`!
       - Also check `passed is True` (if `passed` is not `True` after passing the checks above, return `_gate_failure("verification passed flag is false", "INVALID")`).
   - Also validate optional row-level `reader_settings` / `sparse_headroom_ok` if present in a row (and have `_run_arm` include `sparse_frozen_both_worlds_exact` and `sparse_headroom_ok` from `checks` — without breaking existing `pilot_rows()` fixtures when those optional fields are omitted unless `verification` is provided).
3. Update `_run(args)` to pass `verification=verification, settings=settings` into `evaluate_stage0a_gate(reports, verification=verification, settings=settings)`.
4. Rewrite `_merge_reports(paths)` to be 100% fail-closed and NEVER raise raw `KeyError` on missing shard metadata:
   - Load each shard JSON; validate `paths` is non-empty, every shard is a `dict`, and every shard contains `"settings"` (a `dict`), `"reports"` (a non-empty `list` of dicts), `"verified"` (a `bool`), and `"verification"` (a `list` of dicts).
   - If any shard is malformed, missing metadata keys, has empty `reports`, or has mismatched normalized `settings` across shards: return a structured merge payload with `mode="merge-reports"`, `verified=False`, and `gate=_gate_failure(<clear reason>, "INVALID")` (do NOT raise `KeyError` or `ValueError`!).
   - Compute `verified = all(s["verified"] is True for s in shards) and bool(verification) and all(v.get("passed") is True for v in verification) and all(r.get("prefix_kv_immutable") is True for r in reports)`.
   - Compute `gate = evaluate_stage0a_gate(reports, verification=verification, settings=settings)`.
   - Final fail-closed safety net: if `not verified` and `gate.get("decision") == "GO"`, override `gate = _gate_failure("unverified shard metadata", "INVALID")`.
   - Return `dict(mode="merge-reports", settings=settings, reports=reports, verified=verified, verification=verification, gate=gate)`.

### 2. P1 Fix — Strict Report Consistency Validation (`remapkv/regime2/stage0a_runner.py`)
Problem audited in `09_codex_regime2_v2_audit.md`:
- `evaluate_stage0a_gate()` accepted `trained_eval_prefix_kv_checks == 1` instead of requiring full coverage (`8 * eval_pairs` for `remapkv`, `4 * eval_pairs` for competitors, i.e., `8192` and `4096` at `eval_pairs=1024`).
- `evaluate_stage0a_gate()` accepted contradictory `unrelated_control_exact`, `unrelated_revision_exact`, and `unrelated_degradation_pp` values.

Required implementation in `evaluate_stage0a_gate()`:
1. For `trained_eval_prefix_kv_checks`:
   - Determine expected minimum checks: if `type(r.get("eval_pairs")) is int and r["eval_pairs"] > 0`, `min_checks = (8 if r["arm"] == "remapkv" else 4) * r["eval_pairs"]`; else `min_checks = 1`.
   - Require `type(count) is int and count >= min_checks`; otherwise return `_gate_failure("insufficient or invalid trained_eval_prefix_kv_checks", "INVALID")`.
2. For unrelated preservation consistency:
   - Whenever `"unrelated_control_exact"` or `"unrelated_revision_exact"` is present in a row (for ANY arm), require BOTH to be present (`type(v) in (int, float)` and `0 <= v <= 1`, not `bool`, not `NaN`), AND if `"unrelated_degradation_pp"` is present (always required for `remapkv`), require:
     `abs(100.0 * (r["unrelated_control_exact"] - r["unrelated_revision_exact"]) - r["unrelated_degradation_pp"]) <= 1e-9`
     Otherwise return `_gate_failure("inconsistent unrelated preservation metrics", "INVALID")`.
   - Note: check `type(v) in (int, float)` (which already excludes `bool` in Python since `type(True) is bool`) and `math.isfinite(v)` for all numeric fields.
   - Wait: when `require_pilot_eligibility=True` and `r["arm"] == "remapkv"`, ALSO check whether `unrelated_control_exact` and `unrelated_revision_exact` should be required: YES — require BOTH `unrelated_control_exact` and `unrelated_revision_exact` on `remapkv` rows under `require_pilot_eligibility=True` (and update `pilot_rows()` in `test_regime2_stage0.py` to populate them consistently, e.g. `unrelated_control_exact=0.98, unrelated_revision_exact=0.96, unrelated_degradation_pp=2.0`, and verify existing tests still work cleanly!).
3. For `control_exact` and `revision_exact` (whenever either is present):
   - Require valid numbers in `[0, 1]`, and require Fréchet joint-probability consistency with `both_worlds_exact`:
     `both_worlds_exact <= min(control_exact, revision_exact) + 1e-12` and `both_worlds_exact >= control_exact + revision_exact - 1.0 - 1e-12` (else `_gate_failure("inconsistent control/revision/both_worlds_exact", "INVALID")`).
4. Keep existing `zero_both_worlds_exact` / `zero_state_delta` and `shuffled_both_worlds_exact` / `state_shuffle_delta` consistency checks intact!

### 3. Benchmark Design Fix — 3-Slot 2×2 Anti-Shortcut Construction (`remapkv/regime2/stage0a_benchmark.py`)
Problem audited in `09_codex_regime2_v2_audit.md`:
- Previously `target` had only two slots `A1` and `B2`, and `rejected` was always `("B2", "A1")`. Therefore a heuristic that simply inverted the rejected tag (`if rejected == B2 -> A1; elif rejected == A1 -> B2`) achieved `100%` paired accuracy without reading the official update at all.

Required 3-slot 2×2 orthogonal fix in `make_pair()`:
1. Assign **3 archive slots** `{A1, B2, C3}` to `target` (using record indices `0, 1, 3` — note `n = min(32, max(4, seq_len // 256)) >= 4` ALWAYS, even at `seq_len=256`!):
   - Using orthogonal bits of `design = seed + index` (full 256-cycle factorial balance over bits 0..7):
     - `sham_after = design % 2` (bit 0)
     - `first = (design // 2) % 2` (bit 1)
     - `recency_flip = (design // 4) % 2` (bit 2)
     - `question_idx = (design // 8) % 2` (bit 3)
     - `update_idx = (design // 16) % 2` (bit 4)
     - `sham_idx = (design // 32) % 2` (bit 5)
     - `rev_is_c3 = (design // 64) % 2` (bit 6): `rev_tag, third_tag = ("C3", "B2") if rev_is_c3 else ("B2", "C3")`
     - `same_rejected = (design // 128) % 2` (bit 7):
       - If `same_rejected == 0`: `rejected_tags = (rev_tag, "A1")` (opposite active slot rejected)
       - If `same_rejected == 1`: `rejected_tags = (third_tag, third_tag)` (identical 3rd target slot rejected in BOTH worlds!)
   - `official_tags = ("A1", rev_tag)`
   - `rejected = [sham.format(tag=tag, name=target) for tag in rejected_tags]`
   - `official = [update.format(tag=tag, name=target) for tag in official_tags]`
2. Archive record assignment:
   - `n = min(32, max(4, seq_len // 256))`
   - Sample `n - 2` distinct entity names: `names = rng.sample(population.split(), n - 2)`; `target, unrelated = names[:2]`, distractors = `names[2:]`.
   - Record index mapping:
     - `i == 0`: `target`, tag `"A1"`, code `codes[0]` (control gold, revision stale)
     - `i == 1`: `target`, tag `rev_tag` (`"B2"` or `"C3"`), code `codes[1]` (revision gold, control stale)
     - `i == 2`: `unrelated`, tag `"D4"`, code `codes[2]` (preservation gold — `unrelated_answer = codes[2][0]` unchanged!)
     - `i == 3`: `target`, tag `third_tag` (`"C3"` or `"B2"`), code `codes[3]` (3rd target archive slot!)
     - `i >= 4`: distractor entity `names[i - 2]`, tag `("A1", "B2", "C3", "D4")[i % 4]`, code `codes[i]`.
   - Preserve archive placement guarantees: `0` and `1` still placed in opposite halves (`first = (design // 2) % 2`), all records wholly remote (`page >= 1` and `< (seq_len - local_window) // page_size`), `positions[0] // page_size != positions[1] // page_size`, full empty spacer page at 4K/16K, identical `archive` and `archive_ids` between `control_doc` and `revision_doc`, zero payload leakage, and exact `swap_archive_payloads` / `strip_evidence_payloads` behavior on `positions[0]` and `positions[1]`.
3. Verify mathematically and via unit tests across 256 consecutive pairs (`index in range(256)`) for all 3 splits (`train`, `dev`, `test`):
   - **Last tag heuristic** (both raw last tag in `archive+suffix` AND last tag restricted to target slots `{A1, B2, C3}`): paired accuracy `<= 0.55` (exact `0.50`).
   - **First tag in directive heuristic**: paired accuracy `<= 0.55` (exact `0.50`).
   - **Optimal rejected-tag inversion heuristic** (evaluating EVERY possible mapping from rejected tag `{A1, B2, C3} -> {A1, B2, C3}`, or best-case oracle inversion): paired accuracy `<= 0.30` (exact `0.25`!).
   - **Tag-frequency multiset heuristic** (`Counter(tags in initial + suffix)`): paired accuracy `<= 0.55` (exact `0.50`).
   - Zero contradiction: in every world, `rejected_tag != official_tag` and both are valid slots of `target` present in `world.archive`.

### 4. Unit Tests (`remapkv/tests/test_regime2_stage0.py`)
1. Update existing tests affected by the 3-slot target archive and strict pilot/merge requirements:
   - `test_every_record_is_wholly_remote_and_sink_is_header_and_filler`: `names.count(doc.entity) == 3 and len(set(names)) == len(names) - 2`.
   - `test_sham_order_defeats_last_record_tag_heuristic`: expand to verify ALL FOUR shortcuts simultaneously (last tag, first tag, optimal invert-rejected-tag `<= 0.30`, tag-frequency `<= 0.55`), plus balanced `sham_after`, balanced `rev_tag ∈ {B2, C3}`, balanced `same_rejected`, and non-contradictory `rejected_tag != official_tag`.
   - `pilot_rows()`: include consistent `unrelated_control_exact=0.98`, `unrelated_revision_exact=0.96`, `unrelated_degradation_pp=2.0`, `control_exact`, `revision_exact`.
   - `test_merge_24_single_arm_shards_preserves_gate`: supply valid `PRODUCTION_SETTINGS` and valid `verification` entries in the 24 shards.
2. Add comprehensive negative regression tests proving EVERY audited bug fails closed:
   - Merging 24 shards where all shards fail `sparse_headroom_ok` (`verified=False`) -> `verified is False` and `gate["decision"] == "DIAGNOSTICALLY_INADEQUATE"` (NEVER `"GO"`).
   - Merging 24 shards with empty `verification=[]` -> `gate["decision"] == "INVALID"`.
   - Merging 24 shards with 4-layer `adapted_layers=[12, 16, 20, 24]` -> `gate["decision"] == "INVALID"`.
   - Merging shards with missing metadata keys (`"settings"`, `"reports"`, `"verified"`, `"verification"`) -> returns structured `gate["decision"] == "INVALID"` (NO raw `KeyError`!).
   - `trained_eval_prefix_kv_checks == 1` (or `4095` for competitor / `8191` for `remapkv`) -> `gate["decision"] == "INVALID"`.
   - Contradictory `unrelated_control_exact` / `unrelated_revision_exact` vs `unrelated_degradation_pp` -> `gate["decision"] == "INVALID"`.
   - Violated Fréchet bounds (`both_worlds_exact > control_exact`) -> `gate["decision"] == "INVALID"`.

---

## Verification Commands (MUST RUN AND REPORT EXACT COUNTS)
1. Run full `remapkv` pytest suite in WSL `csbapr-gpu-py310` (or repo conda env):
   ```bash
   pytest -q remapkv/tests/test_regime2_stage0.py
   pytest -q remapkv/tests/
   ```
2. Verify `sha256sum remapkv/phase2_benchmark.py` still equals `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`.
3. Verify `git diff --name-only` lists ONLY the 3 whitelisted files.
4. Report exact test counts, shortcut rates across 256 pairs per split, and a concise summary in English.
