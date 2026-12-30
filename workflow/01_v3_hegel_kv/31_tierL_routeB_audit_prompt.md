# Tier-L Forensic Read-Only Audit: Route B (`KVBindHier-NL` + `Qwen2.5-3B` Ceiling Check)

**Language requirement**: Write your entire audit report strictly in **English**.

## Scope (Read-Only — Do NOT Edit Any Files!)
Audit ONLY the 5 newly created Route-B files (plus read-only checks against frozen repo interfaces):
1. `hegelkv/sota_bench/synth_nl_gen.py`
2. `hegelkv/sota_bench/kvbind_nl.py`
3. `hegelkv/sota_bench/train_eval_kvbind_nl.py`
4. `hegelkv/sota_bench/diag_qwen3b_ceiling.py`
5. `hegelkv/tests/test_kvbind_nl.py`

## Concrete Checklist (Inspect Line-by-Line!)
1. **Frozen Boundaries & Unintended Edits**:
   - Confirm via `git status -s` and `git diff --stat 6b63f81 -- remapkv/ hegelkv/interface.py hegelkv/__init__.py hegelkv/modules/` and `git diff --stat HEAD -- hegelkv/sota_bench/ hegelkv/tests/` that ZERO existing files were modified.
2. **Zero Leakage & Dataset Quality (`synth_nl_gen.py`)**:
   - Disjoint domains/slots/templates/values across `train`, `val`, `test` (check actual sets, not just `assert_disjoint_splits()`!).
   - Zero LongMemEval / NoLiMa sentences, answers, or templates leaked.
   - Balanced role distribution (`current` ~50%, `previous` ~15%, `initial` ~10%, `compare` ~15%, `non_update` ~10%) WITHOUT magic synthetic role-leaking keywords (`[UPDATE]`, `Vault`, `Project X`) or brittle one-phrase-per-role shortcuts! Check whether `current` includes implicit phrasings without "currently".
   - Hard negatives (`reaffirm`, `diff_attr`, `lookalike`, `non_update`) genuinely avoid spurious `stale_unit_mask=True` / `superseded_unit_indices`.
   - Unit alignment uses `open_domain_policy.parse_public_units` accurately with exact half-open token spans and page weights matching `LongMemEval-KU` ChatML rendering.
3. **Causal Integrity, Math & Ablation Fairness (`kvbind_nl.py`)**:
   - `mode_w_chunk_wy` and `signed_norm` are imported from `hegelkv.r6_kvbind_hier` (no re-implemented cheating shortcuts).
   - Strict causality: future units `t > cut` cannot leak into write gates, `M_live`/`M_init`/`M_prev` snapshots at `cut`, `overwrite_logit[:cut+1]`, or `supersede_logits[:cut+1, :cut+1]`. Check `tril`/`triu` masks and normalization carefully!
   - Ablations (`pairwise`, `wy_current_only`) are clean, fair controlled comparisons (no accidental bugs disabling gradients or altering evaluation).
   - Check whether the 4-way role head / `guard_current` / `stale_prob` computation has any subtle bug (e.g., wrong dim, detached grad killing learning, NaN under BF16/FP32, wrong sign in SnapKV score modulation).
   - Check **exact zero-gate no-op**: when `max(stale_prob_page) < act_thresh`, delta scores MUST be exact zeros, `excluded_pages` empty, `activated=False`, `noop=True`.
   - Check `B_Tree` (`b1_symtree`-style directory) handles partial groups, fixed budget `K`, duplicate prevention, and ineligible pages cleanly.
4. **Strict Training/Val/Zero-Shot Isolation (`train_eval_kvbind_nl.py`)**:
   - `cache-features` and `train` touch ZERO LongMemEval/NoLiMa files.
   - `act_thresh` tuning and checkpoint selection (`ckpt_best.pt`) happen STRICTLY on synthetic `val` (never `test`, never KU/NoLiMa).
   - `eval-zeroshot` passes ONLY `PublicDocInput` (rendered tokens, public units, `unit_l12`, `unit_l20`, `q_l12`, `q_l20`) to `B_Snap`/`B_Snap_R`/`B_Tree` — ZERO evaluator evidence spans, pages, or answers leak!
   - Verify `val_stale_auroc`, `val_stale_f1`, `val_stale_fp_rate`, `val_noop_exact_rate`, and `eval-zeroshot` paired stats/McNemar/progress ticks are mathematically accurate.
   - Check batch padding/masking in `train` mode for any padding-leak or division-by-zero edge case.
5. **MEIS-v3 Efficiency Rules**:
   - `grad_checkpoint=False` by default everywhere.
   - `del model.layers[max_layer + 1:]` BEFORE `.to(device)` in `load_truncated_qwen_backbone` (and when extracting 1.5B R6 routes in `diag_qwen3b_ceiling.py`!).
   - Row-by-row `batch=1` encoding for long frozen prefixes (`seq_len > 4096` or `batch > 1`).
   - SM75-safe chunked attention when running on pre-Ampere GPUs (RTX 2080 Ti `node007`). Check whether `Qwen2Model` forward in `extract_l12_l20_features` uses SDPA without triggering a 12 GB quadratic math attention matrix on SM75 16K!
6. **`diag_qwen3b_ceiling.py` (3B Ceiling & 11 GB SM75 Safety)**:
   - Does NOT call `replay_engine.run_shared_prefix_item` (which hardcodes 28 layers / 12 heads).
   - Late layers and heads parameterized dynamically for 36-layer / 16-head `Qwen2.5-3B-Instruct`.
   - `<= 10.2 GB` VRAM guard works cleanly on an 11 GB RTX 2080 Ti (`node007`) — check `set_per_process_memory_fraction` passes indexed `torch.device("cuda", idx)` (remember Turn-5 bug!), checks chunked prefill correctness (RoPE positions, causal mask, KV equivalence vs single-shot!), and checks peak memory accounting (no lingering `PrefixState` or dual 1.5B+3B models on GPU simultaneously).
   - `r6_parity.json` replay strictly verifies `prefix_sha256` & `question_sha256`.
   - `Orole_replay_k16` handles edge cases cleanly (`>=3` evidence sessions, empty `earlier` set, short pool `< K`) and is clearly flagged `evaluator_oracle=True`.
7. **Test Coverage (`test_kvbind_nl.py`)**:
   - Are the 7 tests genuine (not vacuous mocks)? Do they actually catch regressions?

## Output Format
Produce a concise, evidence-cited Markdown report with:
- Severity-ranked findings: **P0 (blocking bug / leakage / OOM / wrong math)**, **P1 (important risk or edge case)**, **P2 (minor cleanup/note)** with exact `file:line` citations and concrete fix guidance.
- Explicit final line: **`VERDICT: PASS_P0_ZERO`** (if P0 count == 0) or **`VERDICT: FAIL_P0_<N>`**.
