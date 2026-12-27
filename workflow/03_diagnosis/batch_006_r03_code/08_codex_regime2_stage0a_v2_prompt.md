# Neon Surgical Harness Prompt — Empirically Verified Regime 2 Stage 0A v2 Fixes (Page-0 Attention Sink, All-28L Sparse + Factorized Adapters, Non-Colliding Entities & Unambiguous Sham)

Please respond strictly in **English**.

## 1. Context & Empirical Root-Cause Findings on Real Pretrained `Qwen2.5-1.5B-Instruct`
Our live pretrained `Qwen2.5-1.5B-Instruct` probes on `jtl110gpu2` (`4K` & `16K`) verified all engineering invariants (`prefix_kv_immutable=True`, `zero_adapter_max_abs_diff=0.0`, `resource_parity=True`, `evidence_removed=True`) AND uncovered three exact empirical blockers that caused `oracle_both_worlds_exact` to fail (`6.25%` @ 4K, `0%` @ 16K) — and we already verified the exact fix on real `Qwen2.5-1.5B-Instruct` (`task-1743`), jumping `oracle` straight to **`10/10 (100%)` at BOTH 4K AND 16K**:
1. **Mandatory Page-0 Attention Sink**: Pretrained `Qwen2.5-1.5B-Instruct` collapses into degenerate tokens when sparse attention drops page `0`. Keeping page `0` permanently visible (`selected[..., 0] = True`, reserved strictly for header+filler, excluded from the `top_k` remote slots) immediately restores clean generation.
2. **All-Layer Sparse Routing & Adaptation**: When only 4 layers `(12, 16, 20, 24)` received oracle/sparse routing while the other 24 layers ran unadapted sparse, even a 4-layer oracle collapsed to `10%` at 16K (`60%` at 4K) because `Qwen2.5-1.5B`'s retrieval/copy heads span the full 28-layer stack! By contrast, applying sparse routing (`page 0 sink + top_k=4 + local_window=512`) across ALL 28 layers (`0..27`) — with `oracle_evidence` selecting `{page 0, gold_page} + local_window` across ALL 28 layers — achieved **`10/10 (100%)` at 4K AND `10/10 (100%)` at 16K** while frozen `sparse_frozen` scored `0–30%` (`70–100 pp` headroom!). Furthermore, because the prefix state `(M, G)` is built once from frozen prefix layer 12 during prefill BEFORE Phase 2 online QA starts, ALL 28 layers (`0..27`) can read `(M, G)` cleanly via compact factorized per-layer projections (and `attuner_qlora` now matches ATTUNER v3's exact all-layer pre-norm pre-RoPE query adaptation!).
3. **Non-Colliding Entities, Strict Remote Placement & Unambiguous Sham Wording**:
   - The previous `8×8` first+last name Cartesian product caused heavy first/last name collisions across distractors sharing `[A1]/[B2]` tags. Replacing them with strictly disjoint single-word proper entity names per split eliminated `100%` of distractor-entity confusions (`0/12` errors).
   - Previously, placing `"Select [B2] for X" was just a draft.` right after `X now uses [B2].` created a genuine human-level contradiction. Using unambiguous official-vs-rejected wording (`OFFICIAL CONFIRMED UPDATE: For Project {name}, the active slot is now [{tag}].` vs `REJECTED PROPOSAL (DO NOT USE): Someone suggested [{other_tag}] for Project {name}, which was rejected.`) balanced 50% BEFORE and 50% AFTER the official update defeats the naive last-tag shortcut (`<= 50%`) while preserving `100%` oracle accuracy!
   - Also keep page `0` strictly header+filler (NO archive records on page 0) and keep ALL archive records strictly remote (`< seq_len - local_window`, aligned within single 64-token pages) so neither `gold_page` nor `stale_page` leaks into the 512-token local window!
4. **Stage 0A Training Loss Default (`lambda_kl = 0.0`)**: Because frozen `dense_frozen` `Qwen2.5-1.5B-Instruct` scores only `0–20%` on indirect pointer revisions at 4K/16K, distilling from `dense_frozen` would teach wrong stale answers! Default `lambda_kl = 0.0` in `stage0a_runner.py` (keeping `--lambda-kl` CLI flag fully supported & tested for tasks with strong dense teachers), using uniform `L_answer + lambda_route * L_route` (`lambda_route = 0.5`) across all 4 comparable sparse trainable adapters!

## 2. File Whitelist (STRICT)
- **ALLOWED to edit ONLY**:
  - `remapkv/regime2/rope_adapter.py`
  - `remapkv/regime2/stage0a_benchmark.py`
  - `remapkv/regime2/stage0a_runner.py`
  - `remapkv/tests/test_regime2_stage0.py`
- **STRICTLY FORBIDDEN to modify**: ANY file outside those 4 files (frozen `phase2_benchmark.py` SHA-256 MUST stay `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`).

## 3. Exact Engineering Specifications

### 3.1 `remapkv/regime2/rope_adapter.py`
1. **Page-0 Attention Sink in `sparse_attention()`**:
   - Always keep page `0` visible (`selected[..., 0] = True`, i.e., tokens `0 .. min(page_size, prefix_len) - 1`).
   - Exclude page `0` from the `top_k` remote ranking (`ranking[..., 0] = -torch.inf` when `n_remote > 1`) so all `top_k` remote slots select genuine remote pages `1 .. n_remote - 1`.
   - For **`oracle_evidence`** (`oracle_pages is not None`): isolate ONLY `{page 0 (sink), oracle_pages}` + `local_window` + causal online tokens (NOT forcing `top_k - 1` distractor pages alongside `gold_page`!). Still compute and return the full pre-selection `pages` scores as before.
   - Guard edge cases cleanly (e.g., short unit-test prefixes where `n_remote <= 1` or `oracle_pages == 0`).
2. **All-Layer Sparse Routing & All-Layer Factorized Adapters (`adapted_layers = None` defaults to `tuple(range(depth))`)**:
   - Default `DEFAULT_LAYERS = None` (resolving to `tuple(range(config.num_hidden_layers))`, i.e., all `28` layers on `Qwen2.5-1.5B-Instruct`, all `3` layers on `tiny`!) while still accepting an explicit `adapted_layers` tuple if passed.
   - Because all `28` layers are now adapted (matching ATTUNER v3's exact all-layer pre-norm pre-RoPE query adaptation!), choose clean compact low-rank dimensions for `28` layers so total trainable parameters stay lightweight (`~500K–900K` params, `< 0.06%` of 1.5B, fast & low VRAM) AND preserve **EXACT `±8%` parity**:
     - `attuner_qlora`: all-28-layer low-rank pre-norm pre-RoPE Q-LoRA (`rank` chosen to match `remapkv` within `±8%` on `trainable_params` and `online_adapter_flops_per_token`; `static_zero_prefix_write_flops = True`).
     - `remapkv`: shared single `32×32` FP32 causal writer (reading frozen layer-12 prefix hidden states) + compact per-layer factorized pre-norm pre-RoPE query read heads on all `28` layers (e.g., per-layer `h -> r_l -> 32` / `32 -> r_l -> q_dim` or shared low-rank basis + per-layer factors — keep zero-initialized output projection so Step-0 exact logit diff stays **`0.0`**!).
     - `residual_recurrent`: identical shared `32×32` FP32 causal writer + matched all-28-layer shared-residual injection BEFORE `input_layernorm` (exact `0%` param & FLOP delta vs `remapkv`!).
     - `gdn_residual`: matched `32×32` GDN writer + matched all-28-layer shared-residual injection BEFORE `input_layernorm` — matched within **`±8%`** of `remapkv` on `trainable_params`, `online_adapter_flops_per_token`, AND `total_request_adapter_flops` at BOTH `4096` and `16384`!
   - Preserve exact prefix KV SHA-256 immutability across ALL 28 layers and verify `16K` BF16 peak VRAM stays comfortably `< 6.5 GB`!

### 3.2 `remapkv/regime2/stage0a_benchmark.py`
1. **Disjoint Single-Word Proper Entity Pools Across `train`, `dev`, `test`**:
   - Provide `>= 36` unique, single-word, non-colliding entity names per split (strictly disjoint across `train`, `dev`, `test` — e.g., animals/birds for `test`, minerals/elements/gems for `dev`, geographical/botanical names for `train` — zero overlapping words or sub-words across splits, and zero shared first/last names within any document!).
   - Keep `n` archive records well separated (`16` records at `4K`, `32` records at `16K`, or `min(32, max(4, seq_len // 256))`, scaled down cleanly for tiny `<= 512` unit-test lengths).
2. **Page-0 Pure Sink + Strict Remote Record Placement + Whole-Page Alignment**:
   - Ensure page `0` (`tokens 0 .. page_size - 1`) contains ONLY the instruction header + filler (ZERO archive records on page `0`!).
   - Ensure EVERY archive record starts and ends inside a single `page_size`-token page (for `seq_len >= 1024`) AND ends strictly before `seq_len - local_window` (default `local_window = 512` for `4K/16K`, scaled cleanly for tiny `seq_len <= 512`) so BOTH `gold_page` and `stale_page` are ALWAYS strictly remote (`1 <= page < (seq_len - local_window) // page_size`) and `gold_page != stale_page`!
3. **Clear Official-vs-Rejected Sham Wording & 50/50 Anti-Shortcut Balance**:
   - Include a crisp 1-sentence system/user header explaining the rule (`Follow ONLY official confirmed updates; ignore rumors and rejected proposals.`) inside page `0`.
   - Use **split-disjoint** record, official-update, rejected-sham, and question templates across `train` / `dev` / `test`!
   - Ensure the sham clause ALWAYS names the **opposite** (or non-active) tag cleanly marked as REJECTED / UNAPPROVED / FALSE RUMOR (NEVER contradicting the official update's active tag!) and alternate sham placement **50% BEFORE and 50% AFTER** the official update directive!
   - Keep the exact `test_regime2_stage0.py` anti-shortcut check verifying naive "last mentioned slot tag" gets **`<= 55%`** paired accuracy AND zero payload string or token-sequence leakage in the suffix/question!

### 3.3 `remapkv/regime2/stage0a_runner.py`
1. Change default `--lambda-kl` to `0.0` (while keeping `--lambda-kl > 0` fully supported & tested when requested; default `lambda_route = 0.5`).
2. In `_verification()` (`--verify-only`): also report `dense_both_worlds_exact` and `sparse_frozen_both_worlds_exact` alongside `oracle_both_worlds_exact` and `stripped_exact`, so `--verify-only` directly checks BOTH `oracle_competent` (`>= 0.85`) AND `sparse_headroom_ok` (`oracle - sparse_frozen >= 0.05` / `sparse_frozen <= 0.95`) in a single run!
3. Add optional `--shard-arm` / single-arm & single-seed friendly output + `--merge-reports` (or keep existing `--arm <arm> --seed <seed> --seq-len <L>` clean so we can dispatch 24 parallel shards across `jtl110gpu`, `jtl110gpu2`, and `node007` and evaluate them together via `evaluate_stage0a_gate()`!).
4. Keep ALL existing Stage 0A kill-switch gates (`P0-1, P0-2, P1-1..P1-3, P2-1..P2-2`) 100% intact!

## 4. Verification Requirements
1. Update/run `/usr/bin/python3 -m pytest -q remapkv/tests/test_regime2_stage0.py` AND `/usr/bin/python3 -m pytest -q remapkv/tests/` (ALL existing + new tests must pass `100%`, including Page-0 sink preservation, `oracle_evidence` `{0, gold_page}` isolation, all-28L `±8%` resource parity, 16K BF16 peak VRAM canary on tiny/production config, and `<= 55%` last-tag anti-shortcut test!).
2. Verify `sha256sum remapkv/phase2_benchmark.py` equals `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98` and `git diff --stat` touches ONLY the 4 whitelisted files.
3. Do NOT commit or push; return the exact updated 28L resource parity table, 16K VRAM measurement, and pytest summary.
