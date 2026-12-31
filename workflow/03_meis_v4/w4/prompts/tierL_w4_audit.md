# Tier-L Forensic Audit Prompt — MEIS v4 Wave 4 (Pass 1 of 3 Cap)

Respond strictly in **English**.

## Role & Threat-Model Boundary
You are an independent **read-only** forensic auditor (`gpt-6.3-astra @ ultra`). Audit the newly built Wave 4 implementation against `workflow/03_meis_v4/w3/attachments/MEIS_v4_Wave4_dispatch.md` and `workflow/03_meis_v4/w3/12_web_turn11_reply.md`.

**Scientific P0 Threat-Model Boundary (STRICT)**:
- **Blocking `P0` ONLY for real-runtime issues reachable via real production code paths, real models, or real benchmark datasets**:
  1. Crashes, runtime exceptions, shape/device/dtype errors, silent NaN/Inf, wrong denominators, or missing/unsupported rows silently scored as numeric.
  2. Prompt spoilers, ground-truth/eval/future-text leakage into any selector or router (e.g., `directive_page`, `gold_page`, `payload_positions`, answers, question type, or test-question fitting entering `SparsePostingStore`, `CompactSemanticIndex`, `QueryAssociativeExpander`, `ShortlistMaxSimReranker`, `PublicCausalBindingIndex`, or `LocalBlockRepresentativeRouter`).
  3. Unread halo tokens credited in retrieval recall or crossing `visible_spans` / excluded-page boundaries.
  4. Broken R6 payload-permutation invariance (any raw 4-digit payload or digit-`4` feature leaking into `PublicCausalBindingIndex` or masked IDF `B1`).
  5. Broken equal-total-slack placebo math (`Gsafe_gap_after_sink`, `Gsafe_gap_before_tail` not matching `Gsafe` total positional span, or failing to detect mismatched `prefix_hash`/`question_hash`/`survivor_hash`/`route_hash_rope_indep`).
  6. Broken W3 IDF parity (`SparsePostingStore.route_idf` diverging from `hegelkv/v4/w3/scout.py`'s `route_idf_lexical`), or dense vector allocations hiding inside the sparse-only store.
  7. Cross-arm contamination / leaked closures in `run_path_c.py` `--mode serving`, broken `p95_suppressed` logic for `n < 16`, or cross-worker schema incompatibilities preventing `aggregate_wave4.py` from parsing real outputs cleanly.
  8. Broken frozen-gate / frozen-write invariance in `t6_read_probe.py`.
  9. Any unauthorized modification to protected mainline/quotient/W3 paths (`git diff --stat 744ff24`).
- **Out-of-scope (MAX `P2`, log briefly only — NEVER mark `P0`)**:
  - Hypothetical manual tampering/forgery of on-disk JSON/JSONL artifacts.
  - Micro-style / naming / comment / formatting nits.

## Files to Audit (read-only)
- `hegelkv/v4/w4/__init__.py`
- `hegelkv/v4/w4/contracts.py`
- `hegelkv/v4/w4/postings.py`
- `hegelkv/v4/w4/expansion.py`
- `hegelkv/v4/w4/semantic.py`
- `hegelkv/v4/w4/run_path_a.py`
- `hegelkv/v4/w4/state.py`
- `hegelkv/v4/w4/fixture_r6_load.py`
- `hegelkv/v4/w4/run_path_b.py`
- `hegelkv/v4/w4/layout.py`
- `hegelkv/v4/w4/perf.py`
- `hegelkv/v4/w4/run_path_c.py`
- `hegelkv/v4/w4/t6_read_probe.py`
- `workflow/03_meis_v4/w4/aggregate_wave4.py`
- `tests/v4/w4/*.py`

## Output Format
1. **Verdict**: `PASS_P0_ZERO` or `FAIL_P0_OPEN`.
2. **Checklist Table**: item (1–9 above), status (`PASS` / `FAIL` / `NOTE`), exact `file:line` evidence.
3. **Findings**: grouped strictly by `P0` (real-runtime blockers only), `P1` (important non-blocking issues), `P2` (minor notes). For each `P0`, provide exact `file:line`, concrete failure scenario under real runtime, and minimal surgical fix recommendation.
