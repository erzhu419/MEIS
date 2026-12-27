# Neon Surgical Harness Prompt — Stage 0A v4: 16K Pretrained Oracle Competence + Lossless Performance Optimization

Please read all instructions carefully and respond strictly in **English**.

## Background & Measured Pretrained Evidence (`Qwen2.5-1.5B-Instruct`, RTX 3080 Ti)
1. **Oracle Competence Diagnostics (`t242633`, `t242641`, `t242644`, `t242647`)**:
   - On 32 held-out `test` pairs with real `Qwen2.5-1.5B-Instruct`, v3 (`[A1]/[B2]/[C3]` + 4-char alphanumeric codes + 150-line filler) scored only `78.1%` @ 4K and `53.1%–56.2%` @ 16K on `oracle_both_worlds_exact` (below the locked `>= 85%` diagnostic gate).
   - Root-cause breakdown: (a) 100% of 4K failures and half of 16K failures echoed slot tag `'A1'` instead of the 4-char code; (b) random 4-char alphanumeric strings caused multilingual BPE drift (`'2J3状态'`, `'Yspanish'`) at 16K; (c) 150-line filler repeated `10×+` at 16K.
   - Controlled 32-pair ablation `t242647` (`V3_word_digits4_prefix`) **decisively solved both**: word slot labels (`[Alpha]/[Beta]/[Gamma]/[Delta]`), 1,000-line pure-English non-numeric diverse prose filler, 4-digit split-disjoint numeric codes (`0001–9999`), and assistant format anchor `"Code: "` lifted real pretrained `Qwen2.5-1.5B-Instruct` to:
     - **4K**: `oracle = 100.0% (32/32)`, `sparse_frozen = 34.4%` (`65.6 pp` headroom), `dense = 28.1%`.
     - **16K**: `oracle = 87.5% (28/32)`, `sparse_frozen = 28.1%` (`59.4 pp` headroom), `dense = 18.8%` (with the only 4 misses on the 4th digit because the archive used `":\n0911"` while the prompt used `"Code: "` — aligning the archive record to end with `"Code: 0911\n"` makes the format 100% consistent).
2. **Performance Profiling (`t242639`, `>= 20 min` Detour Triggered by `t242633` taking `24m55s`)**:
   - Measured 16K single-world breakdown on RTX 3080 Ti:
     - `cpu_sha256 (hash_prefix_kv) = 413.9 ms` (`16×/pair` in `_evaluate` = `1.88 hours` pure CPU hashing per 16K shard; `verify_decoding=True` in `--verify-only` hashed per-token = `25 min` for 32 pairs!).
     - `prefill = 1,098.5 ms/world` (`2,197 ms/pair`), whereas shared `archive` prefill + 2 small suffix extensions takes `1,065 + 2×107 = 1,279 ms/pair` (`-42%` prefill time).
     - `PrefixWriter` (`state`) = `471.0 ms/world` (512 Python steps calling cuSOLVER `cholesky_ex` + `2× solve_triangular` instead of reusing `core.cached_solve32` + `core.SolvedSupport`).
     - `fwdbwd` = `1,922.8 ms/world` (56 layer calls copying 470 MB via `torch.cat((prefix_kv[0], k))`, casting 16,384 keys to FP32, and computing dense 16,409-token softmax & `weights @ v` even though `<= 864` tokens are visible!).

## Strict File Whitelist (EDIT ONLY THESE 4 FILES)
1. `remapkv/regime2/stage0a_benchmark.py`
2. `remapkv/regime2/rope_adapter.py`
3. `remapkv/regime2/stage0a_runner.py`
4. `remapkv/tests/test_regime2_stage0.py`

### Forbidden Files (DO NOT TOUCH)
- `remapkv/phase2_benchmark.py` (frozen SHA-256 `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`)
- `remapkv/core.py` (already audited PASS — reuse `core.cached_solve32` and `core.SolvedSupport` directly without modifying `core.py`!)
- Any file outside the 4 whitelisted files above.

---

## Exact Required Changes

### Part A — Benchmark Upgrade for >= 85% Pretrained 16K Oracle Competence (`remapkv/regime2/stage0a_benchmark.py`)
1. **Word Slot Labels (Zero Alphanumeric Confusion, Zero Entity Collision)**:
   - Replace `("A1", "B2", "C3", "D4")` with `("Alpha", "Beta", "Gamma", "Delta")`.
   - Verify none of `"Alpha"`, `"Beta"`, `"Gamma"`, `"Delta"` appear in any split's entity list.
   - Preserve the exact 3-slot 2×2 orthogonal anti-shortcut design over all 8 binary factors (`design = seed + index`, 256-pair cycle):
     - `rev_tag, third_tag = ("Gamma", "Beta") if rev_is_c3 else ("Beta", "Gamma")`
     - `official_tags = ("Alpha", rev_tag)`
     - `rejected_tags = (third_tag, third_tag) if same_rejected else (rev_tag, "Alpha")`
     - Target owns slots `"Alpha"` (index `0`), `rev_tag` (index `1`), `third_tag` (index `3`); `unrelated` owns `"Delta"` (index `2`); distractors `i >= 4` cycle `("Alpha", "Beta", "Gamma", "Delta")[i % 4]`.
     - Initial notices in `_NOTICES` reference `[Alpha]` instead of `[A1]`.
2. **4-Digit Split-Disjoint Numeric Codes (`0001–9999`)**:
   - `_MASK = "0000"`.
   - In `_payloads(tokenizer, rng, split, count)`: generate 4-digit numeric codes (`string.digits`, `k=4`, skipping `"0000"`), partitioned strictly by `zlib.crc32(code.encode()) % 3 == partition`, verified `len(ids) == 4 and tokenizer.decode(ids) == code`.
   - Update `_HEADER` and `_REPLY` to describe `"4-digit numeric codes by slot name"` and `"Output ONLY the 4-digit numeric code (not the slot name) and nothing else."`.
3. **Consistent `"Code: "` Format Anchor (Zero Leakage)**:
   - Archive record format: `label = rng.choice(records).format(tag=tag, name=name) + ". Code: "` and `line = label + codes[i][0] + "\n"`. Verify `token_ids[offset:offset + 4] == codes[i][1]`! (Note: in Qwen2.5 BPE and `TinyTokenizer`, digits `'0'..'9'` tokenize individually without merging with the preceding space!).
   - Assistant prefix: append `"Code: "` to the ChatML assistant footer (`footer = "<|im_end|>\n<|im_start|>assistant\nCode: "` when ChatML special tokens exist, or `" Code: "` for `TinyTokenizer` — wait: make sure `tokenizer.decode(world.question_ids) == world.question` still holds cleanly, and verify `Code: ` leaks ZERO payload digits!).
   - Keep `swap_archive_payloads()` and `strip_evidence_payloads()` working identically (matching `positions[0]` and `positions[1]`, and ensuring `archive.replace(...)` still cleanly replaces only payload codes — since filler has ZERO digits and codes are unique 4-digit strings, zero accidental substring collision!).
4. **1,000-Line Pure-English Non-Numeric Diverse Prose Filler (`_filler_bank`)**:
   - Expand `_filler_bank` to `10 × 10 × 10 = 1,000` distinct natural English sentences (10 subjects × 10 actions × 10 times, ZERO digits, ZERO brackets `[...]`, ZERO `"Project"`, ZERO `"Code:"`, ZERO `"Alpha/Beta/Gamma/Delta"`), plus the small set of short prose lines (`"OK\n"`, `"Done.\n"`, `"All clear.\n"`, `"No damage reported.\n"`, `"On file.\n"`) for exact gap-filling without single-newline padding.
5. **Preserve ALL Existing Invariants**:
   - Identical `archive` and `archive_ids` between `control_doc` and `revision_doc`.
   - Zero page-0 sink contamination (`header` fits on page 0; no records on page 0 or inside `local_window`).
   - Full empty spacer page between records at 4K and 16K.
   - Zero cross-split overlap in entities, 4-digit codes, or templates.
   - ALL 4 shortcuts defeated across 256 pairs on `train`, `dev`, `test`: raw last tag `50%`, target-only last tag `50%`, first directive tag `50%`, optimal rejected-tag inversion `25%`, tag-frequency `50%`.

---

### Part B — Four 100% Exact / Lossless Performance Optimizations (`remapkv/regime2/rope_adapter.py` & `remapkv/regime2/stage0a_runner.py`)

#### Optimization 1: Zero-Concat Gathered `sparse_attention()` (5×–7× Faster `fwdbwd`)
In `remapkv/regime2/rope_adapter.py`:
- Keep `sparse_attention(q, k, v, prefix_len, *, page_size, top_k, local_window, oracle_pages=None, online_k=None, online_v=None)` 100% backward-compatible with callers passing concatenated `(k, v)` (`online_k is None`), AND support separate prefix `(k, v)` + `(online_k, online_v)` so `_layer()` NEVER executes `torch.cat((prefix_kv[0], k), dim=2)` or `torch.cat((prefix_kv[1], v), dim=2)` when `adapted and self.sparse`!
- Inside `sparse_attention`:
  1. Split or accept `prefix_k, prefix_v` (`[..., :prefix_len, :]`) and `online_k, online_v` (`[..., online_len, :]`).
  2. Compute `prefix_scores` (`[B, G, per_group, T, prefix_len]`) and `pages` (`[B, G, T, n_pages]`) cleanly:
     - Compute `(grouped @ prefix_k.mT).float() * (dim ** -0.5)` when `q.dtype == prefix_k.dtype` (for FP32 this is exact FP32; for BF16 this uses BF16 Tensor Cores with FP32 accumulation without casting the entire 16,384-token prefix K to FP32! Verify `zero_adapter_max_abs_diff <= 1e-2` in BF16 and `<= 1e-5` in FP32 — and check that `online_scores` uses exact same precision!).
     - Compute `pages` exactly as before: pad `prefix_scores` to multiple of `page_size` with `-inf`, unflatten `(-1, page_size)`, `.amax(dim=(2, 5))`. Gradients flow cleanly through `pages` for `L_route`!
  3. Instead of creating a dense `[B, G, per_group, T, prefix_len + online_len]` masked softmax and multiplying by ALL `prefix_len` values:
     - Determine the exact set of visible prefix token indices for each `(b, g, t)`:
       - **Sink page (`0 .. min(page_size, remote_end) - 1`)** (or `0 .. min(page_size, prefix_len) - 1`)
       - **Selected remote pages**: either `oracle_pages` (1 page) OR `topk` of `pages[..., 1:n_remote].detach()` (`<= top_k` pages), each expanded to its `page_size` token indices (clamped to `[0, remote_end)` or masking out indices `>= remote_end` so we NEVER double-count any token that also lies in `local_window` or `sink`!!).
       - **CRITICAL ANTI-DOUBLE-COUNTING INVARIANT**: Every visible token in the mathematical union `sink ∪ selected_remote_pages ∪ local_window ∪ causal_online` MUST appear **AT MOST ONCE** (with any duplicate or out-of-range slot masked to `-inf` before `softmax`!).
         - Specifically:
           - `remote_end = max(0, prefix_len - local_window)`
           - Local prefix slice = `[remote_end : prefix_len]` (contiguous slice, zero gather needed!).
           - Remote selected pages strictly in `[0 : remote_end)`:
             - Sink page `0`: indices `0 .. min(page_size, remote_end) - 1`. (If `remote_end == 0`, empty!).
             - Extra selected remote pages (`1 .. n_remote - 1`, or `oracle_pages` if `oracle_pages > 0`): notice `oracle_pages` might equal `0` (same as sink!) or overlap `remote_end` (partial straddling page!). Simply mask out any gathered remote token index `idx` where `idx < page_size` (already in sink) OR `idx >= remote_end` (already in local slice) — **guarantees 0% duplicate tokens under EVERY edge case** (even `oracle_pages == 0`, straddling pages, `prefix_len < page_size`, `remote_end < page_size`, `top_k == 0`, `top_k > n_remote`)!!
     - Gather scores `remote_scores` (`[..., n_remote_gathered]`) from `prefix_scores` and values `remote_v` from `prefix_v` (ONLY `<= (1 + top_k) * page_size = 320` tokens per query instead of `16,384`!!).
     - Concatenate only the compact tensors along the key/value dim:
       - `compact_scores = cat([remote_scores, local_scores, online_scores], dim=-1)` (`<= 864` tokens total!)
       - Apply causal mask ONLY to `online_scores` (tiny `[T, online_len]`), and `-inf` mask to invalid/duplicate remote slots.
       - Compute `compact_weights = compact_scores.softmax(-1).to(v.dtype)` (`20×` smaller tensor!)
       - Compute context via compact weighted sums: `remote_w @ remote_v` + `local_w @ local_v` + `online_w @ online_v` (zero concatenation of `prefix_v` with `online_v`!!).
  4. **Mandatory Strict Equivalence Verification**:
     - Write a unit test comparing the optimized `sparse_attention` (both forward outputs, `pages`, AND backward gradients w.r.t. `q`, `k`, `v`, `pages`) against the naive full-matrix reference across ALL edge cases (`prefix_len` in `0, 1, 3, 5, 11, 16, 67, 256`, straddling pages, `oracle_pages=0`, `oracle_pages` straddling `remote_end`, `top_k=0, 1, 4, 20`, `time=1, 5`, FP32 `atol=1e-5`, BF16 `atol=1e-2`)!
  5. Keep `adapter_resource_profile()` and `_backbone_flops()` **100% UNCHANGED** (all resource parity numbers stay identical!).

#### Optimization 2: Fast CUDA `PrefixWriter` Using Existing `core.cached_solve32` + `core.SolvedSupport` (8×–15× Faster `state`)
In `remapkv/regime2/rope_adapter.py`:
- In `PrefixWriter.forward()` for non-GDN editable arms (`remapkv`, `residual_recurrent`):
  - When `G.is_cuda` and `WIDTH == 32`: use `core.cached_solve32(G, key, last_alpha, L_chol)` + `core.SolvedSupport.apply(G, key, y)` (clamped to `[0, norm_sq]`, maintaining `L_chol` initialized to `torch.eye(32)` and `last_alpha` initialized to `torch.zeros(B)` — on step 0 `L_chol = I` is ALREADY the exact Cholesky factor of `G_0 + I = I`!! After each step update `last_alpha = alpha.detach()` so whenever the deadzone gate emits `alpha == 0`, the warp kernel skips Cholesky completely with ZERO host synchronization!!).
  - Keep the exact fallback `_support(G, key)` for CPU or non-32 widths.
  - Verify `test_block_writer_against_sequential_equations` passes on BOTH CPU and CUDA (`atol=1e-5` forward AND backward gradients match `_support`!).

#### Optimization 3: Fast GPU 256-Bit Byte-Exact KV Fingerprint + Zero Per-Token SHA-256 Overhead (`rope_adapter.py` & `stage0a_runner.py`)
In `remapkv/regime2/rope_adapter.py`:
- Keep `hash_prefix_kv(prefix_kv, prefix_len=None)` **100% UNCHANGED** (exact CPU SHA-256 for `_verify_implementations`, unit tests, and serialized `prefix_kv_sha256_before/after`).
- Add `fingerprint_prefix_kv(prefix_kv, prefix_len=None) -> str`:
  - On CPU: delegates directly to `hash_prefix_kv(prefix_kv, prefix_len)`.
  - On CUDA: computes a 256-bit (4× `int64` -> 64-char hex string) byte-exact digest across **EVERY SINGLE BYTE** of every K and V tensor in all layers directly on GPU (zero 470 MB GPU→CPU copy!), using ONE pre-allocated position index vector `idx` sized to the max word count across tensors so memory overhead is `< 16 MB` and runtime at 16K is `< 5 ms` (instead of `414 ms` CPU SHA-256!):
    - For each `(layer_idx, kv_idx, tensor)`: slice `[:, :, :prefix_len, :]`, view contiguous `uint8` flattened, zero-pad to multiple of 8 bytes if needed, view as `int64`, mix every word with position & tensor salt `(layer_idx, kv_idx, idx)` using splitmix64/FxHash integer arithmetic into 4 independent 64-bit accumulators (sum, XOR-weighted, shifted-mix, rotated/product-mix), plus tensor shape/dtype salt, then `.cpu()` ONLY the 4 `int64` scalars (32 bytes!) and format as 64-char hex.
    - Add a CUDA unit test proving `fingerprint_prefix_kv` is deterministic, matches before/after untouched calls, and detects a **1-ULP / 1-bit flip** at the first, middle, and last element of layer 0 and the last layer!
In `remapkv/regime2/stage0a_runner.py`:
- In `_verification()`:
  - `_verify_implementations()` ALREADY exercises `verify=True` (exact SHA-256 before/after every arm!).
  - Inside the `primary.count` decoding loop in `_verification()`, do NOT pass `verify=verify_decoding` to `RopeAdapter` (which hashed 470 MB on CPU before AND after EVERY SINGLE DECODED TOKEN!). Instead, instantiate `oracle`, `sparse`, `dense` with `verify=False`, and when `verify_decoding=True`, bracket each `prefix` **ONCE** before and after decoding all readers on that prefix using `fingerprint_prefix_kv` (plus exact `hash_prefix_kv` on pair 0!), raising `AssertionError("historical prefix KV mutated")` if mutated!
- In `_evaluate()`:
  - Check exact `hash_prefix_kv` on `index == 0` (the very first pair, all caches!) AND use `fingerprint_prefix_kv` on `index > 0` for every single remaining cache (preserving exact `trained_eval_prefix_kv_checks == 8 * eval_pairs` for `remapkv` and `4 * eval_pairs` for competitors, and still catching ANY mutation on any pair in `< 5 ms`!).

#### Optimization 4: Shared-Archive Prefix Prefill (`rope_adapter.py` & `stage0a_runner.py`, -42% Prefill Time)
In `remapkv/regime2/rope_adapter.py`:
- Add `prefill_pair(self, archive_ids, suffix_ids_pair, position_ids=None) -> tuple[Prefix, Prefix]`:
  - Prefills the shared `archive_ids` ONCE (`archive_len = archive_ids.size(1)`), capturing `writer_hidden` at `self.writer_layer` (`arch_hidden`) and `arch_kv`.
  - For each `suffix_ids` in `suffix_ids_pair`:
    - Builds a **physically separate** cloned `DynamicCache` from `[(k.clone(), v.clone()) for k, v in arch_kv]` (takes `~0.5 ms` on GPU; guarantees ZERO cross-world aliasing or mutation!),
    - Runs `self.backbone.model(input_ids=suffix_ids, past_key_values=cloned_cache, position_ids=suffix_positions, use_cache=True, output_hidden_states=False, return_dict=True)` capturing `suf_hidden` at `self.writer_layer`,
    - Concatenates `writer_hidden = torch.cat((arch_hidden, suf_hidden), dim=1)` and returns two completely independent `Prefix` objects!
  - Handles optional `position_ids` (e.g., `shift_position_ids` by `delta_pos` for translated eval pairs!).
  - Also clean up/del intermediate `arch_kv` right after cloning the 2nd world so peak VRAM stays well under `6.5 GB` at 16K BF16!
- Use `prefill_pair` in `_train()` (whenever `batch_size >= 2` and consecutive worlds come from the same `pair` — prefill the shared pair once, run backward on world 0, delete world 0 prefix, run backward on world 1, delete world 1 prefix!), in `_verification()`, and in `_evaluate()` (for original pair, swapped pair, stripped pair, and position-shifted pair!).
- **Mandatory Strict Equivalence Test**: Verify `prefill_pair` matches two independent `prefill()` calls on `prefix_kv`, `writer_hidden`, `next_position`, and downstream `RopeAdapter` logits (`atol=1e-5` FP32, `atol=1e-2` BF16), AND verify mutating `prefix_a.prefix_kv` NEVER affects `prefix_b.prefix_kv`, AND verify `test_16k_bf16_peak_allocated_and_all_layer_hash` stays `< 6.5 GB`!

---

## Verification Commands (MUST RUN AND REPORT EXACT NUMBERS)
1. Run full `remapkv` pytest suite with CUDA (`csbapr-gpu-py310` or repo Python 3.10 env):
   ```bash
   pytest -q remapkv/tests/test_regime2_stage0.py
   pytest -q remapkv/tests/
   ```
2. Verify `sha256sum remapkv/phase2_benchmark.py` == `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`.
3. Verify `git diff --name-only` lists ONLY the 4 whitelisted files.
4. Print exact shortcut rates across 256 pairs on `train/dev/test` AND verify 16K BF16 peak allocated VRAM `< 6.5 GB`.
5. Report everything concisely in English.
