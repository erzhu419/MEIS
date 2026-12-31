You are Codex (`gpt-6.3-astra @ ultra`) running the **Tier-L Pass 1 Read-Only Forensic Audit** for **MEIS v4 Wave 5**.
Respond in concise **English**.

### Scope & Scientific P0 Threat-Model Boundary
- Working directory: `/home/erzhu419/mine_code/MEIS/.meis_v4_wt`
- Base commit: `4bf76e5` (branch `meis-v4-deep-exploration`)
- Protected mainline boundary: `744ff24` (`remapkv/`, `paper*/`, `phase*/`, `hegelkv/{interface.py,__init__.py,modules/,quotient/,sota_bench/,executor.py,train_eval.py,r6_qwen_adapter.py}`).
- Protected W3/W4 boundary: `4bf76e5` (`hegelkv/v4/{w3,w4}/`, `workflow/03_meis_v4/w4/aggregate_wave4.py`).
- New Wave 5 code under audit:
  - `hegelkv/v4/w5/{__init__.py,contracts.py,postings.py,gate.py,expand.py,binding.py,fixture_r6_w5.py,panels.py,run_t9a_sparse.py,run_t9a_diagnostics.py,run_t9b_serving.py,run_t9c_bright.py}`
  - `workflow/03_meis_v4/w5/aggregate_wave5.py`
  - `tests/v4/w5/`
- Specification: `workflow/03_meis_v4/w4/attachments/MEIS_v4_Wave5_dispatch.md`

### Threat-Model Rule
- **ONLY** real-runtime bugs, crashes, silent NaNs/wrong denominators, cheating/spoilers, train/eval leakage, or inactive claimed mechanisms (`activation_count == 0`) reachable via **real production code paths / real datasets** qualify as blocking **`P0`**.
- Do NOT file `P0` for hypothetical manual tampering of on-disk JSON/JSONL files, synthetic malformed payloads never emitted by real code paths, or off-roadmap micro-threshold pedantry. Mark those `P2` at most.

### Audit Checklist (Read-Only — DO NOT MODIFY ANY FILES)
1. **Protected Boundary Check**: Confirm `0 diff` vs `744ff24` on frozen mainline paths and `0 diff` vs `4bf76e5` on `hegelkv/v4/{w3,w4}/` and `w4/aggregate_wave4.py`.
2. **Dispatch Rule & Anti-Leakage**:
   - No `suite`, `split`, `gold`, `offsets`, `directive_page`, `item_index`, or `label` enters any selector, gate, expander, or `FastPublicBindingIndex`.
   - `FastPublicBindingIndex` masks all digits to `'X'` before lexing, cuts strictly at visibility gaps, never silently picks the first page on `ambiguous`/`revoked`/`missing`/`conflicting`/`unauthorized`.
   - BRIGHT loader strictly detaches `gold_ids`, `reasoning`, `gold_answer` from `BrightQuery` and `CorpusPageBM25Store`.
3. **Math & Operator Fidelity**:
   - `colocation_gate`: 31 deterministic SHA-256 cyclic shifts on sparse hit lists, `c1 >= 2 and p <= 2/32`, subword fragments counted once.
   - `expand.py`: full-vocabulary lift scoring BEFORE truncation, `u(t) = max sqrt(p/max_p) * clip(log p - log p0, 0, 8)`, frozen `NullLogitCache` (no per-item null fitting), E1 top-24, E2 2 mediators/prompt before archive filter + 4 conditioned continuations + geometric mean + max-merge cap 32, weak scoring `E2/max + 0.15*L/max`, `S9` omits lexical term on weak support, `S8` deranges across semantic families BEFORE archive filtering.
   - `postings.py`: W4 `A2`/`A3` parity preserved, positive-only emission to fusion, separate neutral padding with zero score credit, `CorpusPageBM25Store` never mixes documents across page boundaries and keeps `doc_bm25` separate from page-level BM25.
   - **No generated cues ever enter the reader!**
4. **Serving, Cold Timing & Causal Falsifiers**:
   - `run_t9b_serving.py`: `true_cold_ttft_ms` timer strictly starts **before** raw text tokenization with zero hidden precomputation outside cold timer; `cold_speed_floor_exceeded` check exact; one serving arm per process; `M3/M4/M5` freeze selection BEFORE post-selection intervention and preserve identical `page_ids`, `prefix_len`, `resolved_page`, and `directive_page`.
   - `run_t9a_diagnostics.py`: `halo` probes match `±96` local context tokens between 16K and 64K; `reader_bottleneck` reuses exact route manifests without re-routing.
   - `aggregate_wave5.py`: handles missing Wave 5.2 tracks gracefully, correct denominators, finite JSON, exact two-sided McNemar + Holm adjustment, exact Clopper-Pearson intervals, `10,000` bootstrap resamples (`seed=611`).
5. **Output Format**:
   - Start with explicit verdict line: **`VERDICT: PASS_P0_ZERO`** or **`VERDICT: BLOCK_P0`**.
   - List every real `P0` with exact `file:line`, minimal reproduction path, and concise fix direction.
   - Briefly list `P1`/`P2` notes separately (non-blocking).
