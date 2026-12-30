# Surgical Harness Contract: External SOTA Head-to-Head Benchmark (`hegelkv/sota_bench`)

Respond in **English**.

## Hard Constraints (STRICTLY ENFORCE)
1. **NO local training, sweeps, or pytest execution!** Do NOT run `pytest`, Qwen inference, or any training loop on the local machine. Local verification is strictly limited to `python3 -m py_compile` on your edited/created `.py` files and `git diff` boundary checks. (Remote CUDA pytest and GPU runs will be executed afterward on `jtl311linux` / `jtl110gpu` / `jtl110gpu2`.)
2. **NO frozen-boundary modifications!** Keep **0 diff** in `remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, and branch `meis-v2-concentric-kv`. Do NOT import `remapkv/` inside `hegelkv/sota_bench/sparse_qwen.py` (only `hegelkv/sota_bench/datasets.py` may reuse `hegelkv.r6_qwen_adapter._qwen_pair` read-only).
3. **File whitelist (ONLY edit/create these files):**
   - `hegelkv/r6_qwen_adapter.py` (minimal backwards-compatible additions only)
   - `hegelkv/sota_bench/__init__.py`
   - `hegelkv/sota_bench/sparse_qwen.py`
   - `hegelkv/sota_bench/datasets.py`
   - `hegelkv/sota_bench/metrics.py`
   - `hegelkv/sota_bench/run_sota_eval.py`
   - `hegelkv/tests/test_sota_bench.py`
4. **Do NOT commit or push.** Leave changes in the working tree cleanly.

---

## Exact Specifications

### 1. `hegelkv/r6_qwen_adapter.py` (minimal backwards-compatible additions)
Add 3 optional CLI arguments (default behavior must remain 100% identical when omitted):
- `--save-ckpt <Path>`: After `_train(...)`, atomically save (via temp file + `os.replace`) a CPU checkpoint dict with keys:
  `{"arm": args.arm, "seed": args.seed, "ablation_flags": flags, "cfg": {"width": cfg.width, "state_dim": cfg.state_dim, "page": cfg.page, "local_window": cfg.local_window, "top_pages": cfg.top_pages}, "frozen_frontend": args.frozen_frontend, "input_dim": input_dim, "model_state": ..., "frontend_state": ...}`.
  (`frontend_state` is `None` when `frontend is None`; tensors moved to CPU via `.detach().cpu()`.)
  Also allow `--save-ckpt` with `--steps 0` for unit tests.
- `--load-ckpt <Path>`: Load via `torch.load(..., map_location="cpu", weights_only=True)`, validate matching `arm`, `frozen_frontend`, `cfg` dimensions (and `input_dim` when `frontend is not None`), load `model_state` and `frontend_state`, and skip `_train(...)` when `--steps 0`. If `--steps > 0` with `--load-ckpt`, raise a clear parser error unless fine-tuning is explicit (simply reject `--load-ckpt` with `--steps > 0` so checkpoint eval is unambiguously leak-free).
- `--eval-split {dev,test}` (default `"dev"`): Pass `args.eval_split` into `batch(args.eval_split, length, offset, size)` inside `_evaluate(...)` and include `eval_split` in the returned report JSON.
- Add a clean helper function `load_r6_checkpoint(path: Path, device: torch.device | str)` returning `(model, frontend, cfg, meta)` so `hegelkv/sota_bench/run_sota_eval.py` can load trained MEIS checkpoints cleanly without duplicating constructor logic.

### 2. `hegelkv/sota_bench/__init__.py`
Minimal package docstring and exports for `SparseQwenEngine`, `METHOD_NAMES`, dataset loaders, and metric helpers.

### 3. `hegelkv/sota_bench/sparse_qwen.py`
Standalone GQA-native frozen `Qwen2ForCausalLM` sparse-KV attention & greedy generation engine (`batch_size=1`, `@torch.inference_mode()`).
Must work on BOTH real `Qwen2.5-1.5B-Instruct` (`bf16` on CUDA, `float32` on CPU) and tiny `Qwen2ForCausalLM` configs in unit tests.
Must NOT modify HuggingFace global module classes — perform layer-by-layer forward cleanly using `model.model.embed_tokens`, `model.model.layers[i]`, `model.model.rotary_emb`, `model.model.norm`, `model.lm_head`, and `layer.self_attn.{q_proj,k_proj,v_proj,o_proj}` + `apply_rotary_pos_emb`.
Check compatibility with `transformers 5.12.x` `Qwen2RotaryEmbedding` (`rotary_emb(x, position_ids)` returns `(cos, sin)`) and optional `q_norm`/`k_norm` attributes. Also support `position_ids` explicitly for prefix and online tokens!

#### Shared Page Geometry
- `page_size: int = 64`
- `sink_pages: int = 1` (page 0 = tokens `[0, min(page_size, remote_end))`)
- `local_window: int = 512`
- `remote_end = max(0, prefix_len - local_window)`
- `n_remote = remote_end // page_size` (complete remote pages `0..n_remote-1`; page `0` is sink, eligible competing remote pages are `1..n_remote-1` minus `excluded_pages`).
- Any partial remainder tokens `[n_remote * page_size, remote_end)` MUST be kept in the always-visible local/tail slice `[n_remote * page_size, prefix_len)` so NO non-excluded token is silently dropped! (Wait: if `remote_end < page_size`, then `n_remote == 0`, sink is empty, and all prefix tokens `[0, prefix_len)` are in the local slice.)
- `excluded_pages: set[int] | None`: When provided, excluded page IDs (clamped to valid prefix page range `[0, ceil(prefix_len/page_size))`) are strictly masked out of:
  1. `k_min / k_max` / `mean_k` / `snapkv` metadata computation,
  2. page competition rankings, AND
  3. final attention logits (including in `full_kv`, `streaming_llm`, dense early layers `0, 1`, sink, local window, and `forced_pages`!).
  Even better: replacing excluded token logits with `-torch.inf` AND guarding against all-masked rows (never happens since online tokens are visible) ensures modifying an excluded page's K/V to `1e4` produces bit-identical output logits (`atol=0.0`). Note: avoid multiplying `NaN` or `inf` by `0` in matmul — zero out or gather only non-excluded indices! For dense layers (`full_kv` and layers `0,1` of Quest/mean_key) when `excluded_pages` is set, explicitly zero/slice out excluded token keys/values (or pass boolean mask to `F.scaled_dot_product_attention` — better yet, **physically slice `k, v` to non-excluded indices** for `excluded_pages` so even `1e4` or `NaN` values in excluded KV slots cannot touch the output!).

#### Methods (`METHOD_NAMES = ("full_kv", "streaming_llm", "quest_flat", "quest_decode", "quest_hiertree", "snapkv", "mean_key", "forced_pages")`)
For every method, provide:
- `prefill_prefix(prefix_ids, excluded_pages=None) -> PrefixState`: Computes exact causal prefix KV cache + per-layer metadata (in FP32 for `(k_min, k_max)` / `mean_k` / tree nodes) once. Support reusing `PrefixState` across multiple questions on the same prefix (e.g., `R6` matched worlds share the exact same evicted prefix KV!).
- `generate(prefix_state, question_ids, *, method, top_k=4, max_new_tokens=16, forced_pages=None, beam_width=None, dense_early_layers=None, stop_token_ids=None, obs_window=32) -> GenerationResult`:
  - Returns `GenerationResult` dataclass with:
    - `token_ids: list[int]`
    - `text: str`
    - `selected_pages_per_layer: dict[int, list[list[int]]]` (per-layer list over query steps or final decode step; wait — keep memory tiny: store per-layer **union and last-step** selected page sets `selected_pages_last: dict[int, list[list[int]]]` `[H_q][K]` + `selected_pages_union: dict[int, list[int]]` + `late_layer_query_pages: dict[int, list[list[int]]]` for layers `20..27` first online/decode step so late-layer recall & stale-page rate are exact and fast!).
    - `j_rt: float` (exact mean count of candidate pages/tree-nodes scored per sparse query token across sparse layers; `0.0` for `streaming_llm`; `n_eligible_remote` for `full_kv`, `quest_flat`, `quest_decode`, `snapkv`, `mean_key`; exact tree-node expansion count for `quest_hiertree`; `forced_j_rt` override handled by caller for `meis`).
    - `n_eligible_remote: int`
    - `decode_ms_per_tok: float`
    - `prefill_ms: float`
    - `peak_vram_mb: float`
  - **Exact 8 method semantics**:
    1. **`full_kv`**: Dense causal attention over all non-excluded prefix tokens + online tokens across all layers (`j_rt = n_eligible_remote`).
    2. **`streaming_llm`**: `K=0` remote pages (sink page 0 + local/tail + online tokens across all layers, `j_rt = 0.0`).
    3. **`quest_flat`** (ICML 2024 `arXiv:2406.10774`, cached-prefix mode):
       - Default `dense_early_layers = 2` (layers `0, 1` stay full dense, matching official `mit-han-lab/Quest/evaluation/quest_attention.py:L74`).
       - Precompute per-layer, per-KV-head `(k_min, k_max)` of shape `[1, H_kv, n_remote, D]` in FP32 over remote pages `[0..n_remote-1]` (for excluded pages, fill dummy `0` so nothing contaminates bounds; mask page 0 and excluded pages to `-inf`).
       - For every online query token (question + generated tokens) at layers `>= dense_early_layers`:
         Compute exact Quest upper-bound page score for each query head `h` (KV head `g = h // per_group`):
         `score = torch.maximum(q_f * k_min_g, q_f * k_max_g).sum(dim=-1)` (note: mathematically identical to official `sign = where(q>0, 1, -1); (q*sign) @ max(k*sign)` up to positive scaling `1/sqrt(D)`, which preserves argmax/topk!). Expose helper function `quest_envelope_scores(q, k_min, k_max)` cleanly so unit tests verify exact equivalence to the official `sign` formula!
       - Select top-`K` eligible remote pages per query head (never page 0 or excluded pages). Gather ONLY `[sink_tokens, selected_remote_tokens, local_tail_tokens, online_tokens]` for KV head `g`, run exact causal FP32-accumulated softmax attention without expanding full prefix K/V across all 12 query heads.
       - `j_rt = float(n_eligible_remote)`.
    4. **`quest_decode`** (Official `mit-han-lab/Quest` decode-only protocol):
       - During the `question_ids` prompt pass (`q_len > 1`), use dense attention over all non-excluded prefix + question tokens (matching official `QuestAttention.py` `if q_len > 1: flash_forward`).
       - During autoregressive decode steps (`q_len == 1`), apply exact `quest_flat` `(k_min, k_max)` sparse routing on layers `>= dense_early_layers` (default `2`).
       - Note: `question_ids` KV tokens append cleanly to `online_k, online_v` and stay visible during decode.
       - `j_rt = float(n_eligible_remote)`.
    5. **`quest_hiertree`** (Training-Free 4-ary Recursive `(k_min, k_max)` Bounding-Box Tree):
       - Build a bottom-up 4-ary tree over the eligible remote leaf pages (`1..n_remote-1` minus `excluded_pages`), once per layer & KV head on `prefill_prefix`:
         - Level 0 = eligible leaves `[M, D]` (`k_min`, `k_max`, leaf `page_id`).
         - Each next level groups consecutive 4 nodes (padding tail group cleanly without changing min/max of valid children) into parent `k_min = amin`, `k_max = amax` until a single root (or `<= 4` top nodes).
       - Expose standalone helper `build_quest_hiertree(k_min, k_max, eligible_page_ids, fanout=4)` and `search_quest_hiertree(q, tree, top_k, beam_width)` so unit tests directly verify:
         1. Admissibility: parent node score `>= max(child scores) - 1e-5` for all queries!
         2. Exact `j_rt` count: total node evaluations performed across all expanded levels!
       - At each sparse query step (`layers >= dense_early_layers`, default `2`), run top-down beam search with `beam_width = max(4, 2 * top_k)` (unless explicitly passed), maintaining top-`beam_width` internal nodes at each level (expand their children at the next level) and finally selecting top-`top_k` leaf pages.
       - Record exact mean node evaluations per sparse query token as `j_rt`!
    6. **`snapkv`** (`arXiv:2404.14469`, NeurIPS 2024):
       - Default `dense_early_layers = 0` (SnapKV applies observation-window KV selection on all layers).
       - Take the observation window = last `min(obs_window, len(question_ids))` tokens of the question attending densely to the prefix (compute exact `q_obs @ k_prefix^T / sqrt(D)` softmax weights in FP32, masking excluded tokens to `-inf`, average across observation window tokens, apply `F.avg_pool1d(..., kernel_size=5, stride=1, padding=2)` across prefix positions, then sum pooled importance within each 64-token remote page, masking page 0 & excluded pages to `-inf`).
       - Select top-`K` remote pages per layer and per query head ONCE from the question observation window, and reuse that static selected set for every token of question & generation!
       - Also ensure the question tokens themselves are processed causally with those selected pages (and online question KV stays visible). Wait: compute the question's KV using dense prefix attention ONLY to get `q_obs`? Yes! In official SnapKV, prompt prefill runs densely, scores prefix keys via the trailing `obs_window` tokens, compresses/prunes the prefix KV cache to `[sink, top_K_pages, local_window, question]`, and then decodes using that static compressed KV cache! Do exactly that!
       - `j_rt = float(n_eligible_remote)`.
    7. **`mean_key`**:
       - Default `dense_early_layers = 2` (matching Quest).
       - Precompute per-layer, per-KV-head centroid `k_mean(p) = mean_{t in p} K_t` in FP32 over non-excluded tokens.
       - Score `q_h @ k_mean_g^T / sqrt(D)` for each online query token, mask page 0 & excluded pages, select top-`K` remote pages per query head.
       - `j_rt = float(n_eligible_remote)`.
    8. **`forced_pages`**:
       - Default `dense_early_layers = 0` (so MEIS / Oracle-Page truly uses ONLY its supplied `forced_pages` across ALL 28 layers!).
       - Accepts `forced_pages: list[int]` (shared across heads/layers), strips any page that is `0`, `>= n_remote`, or in `excluded_pages`, and attends strictly to `[sink_tokens, forced_remote_tokens, local_tail_tokens, online_tokens]`.
- Also add a clean helper `forward_logits(...)` returning `[1, q_len, vocab]` for `full_kv` and all methods (used by unit tests to verify `full_kv` matches HuggingFace `Qwen2ForCausalLM` and excluded-page perturbation invariance!).
- **CRITICAL memory detail for 16K on 8–12 GB GPUs**:
  - In `sparse_qwen.py`, do NOT materialize `[1, H_q, q_len, prefix_len]` across all 12 heads if `q_len` is large (e.g., `question_ids` = 32 tokens, or `prefix_len = 16384`). Even `q_len=64, prefix_len=16384, H_q=12` is only `50 MB` in FP32, totally fine! For `prefix_prefill` (length 16384), use `F.scaled_dot_product_attention(..., is_causal=True)` (Flash/SDPA kernel) so VRAM stays `< 5 GB`! When `excluded_pages` is provided during `prefill_prefix`, pass `attn_mask` or better yet, run the prefill on a physically masked/excluded prefix? Wait: in R6, `excluded_pages = {directive_page}` — during prefill of the neutral context (or evicted world), remember in `R6-Evicted` the directive tokens should NOT contribute to downstream KV attention! Actually, if `excluded_pages` is set, passing a boolean causal+exclusion mask only works if SDPA doesn't materialize huge `[16384, 16384]` mask in VRAM. Let's check: a 1-batch bool mask `[1, 1, 16384, 16384]` is 268 MB — fine on 12 GB, slightly tight on 8 GB. Even cleaner & 0 extra VRAM: for `R6-Evicted`, **in `datasets.py`**, construct `prefix_ids` for `r6_evicted` using the exact neutral page replacement (matching `hegelkv/r6_qwen_adapter.py:_pair_streams` where `context[lo:hi] = neutral_page`) AND pass `excluded_pages={directive_page}` to `sparse_qwen`! That way BOTH: (1) the downstream KV contains zero leaked directive info, AND (2) `excluded_pages` physically removes the directive page from all sparse/dense attention layers during query & decode with zero 268 MB prefill mask! And for `full_kv` / dense layers during `prefill_prefix` when `excluded_pages` is given in unit tests (small `seq_len <= 1024`), apply the causal+exclusion mask directly (or slice out excluded tokens when `q_len` is online). Make sure the `test_excluded_pages_strictly_never_selected_or_attended` test checks mutating excluded page K/V directly inside `PrefixState` to `1e4` produces **exact zero diff (`atol=0.0`)** during `generate` / `forward_online_logits` across ALL methods!
  - Also pass `use_cache=False` / free intermediate tensors promptly; ensure `prefill_prefix` calls `torch.cuda.empty_cache()` only if needed (not per step — too slow).

### 4. `hegelkv/sota_bench/datasets.py`
Clean dataclasses (`R6EvalItem`, `LongMemEvalItem`, `NoLiMaItem`) and 3 deterministic loaders (NEVER leak answers, gold page IDs, or evidence flags into prompts!):
1. `load_r6_items(tokenizer, seq_len, split="test", n_pairs=64, seed=1, evicted=True, page_size=64, local_window=512)`:
   - Reuses `hegelkv.r6_qwen_adapter._qwen_pair` with the exact same seed scheme (`random.Random(f"v3/r6/{split}/{seed}/{seq_len}").getrandbits(63)`).
   - For `evicted=True`, replaces `prefix_ids[lo:hi]` on `directive_page` with `pair.neutral_page` (matching `_pair_streams`!), sets `excluded_pages = {directive_page}`, AND preserves `directives` separately so `r6_evicted` truly has ZERO directive leakage while `r6_retained` keeps the original world `prefix_ids` intact with `excluded_pages = set()`.
   - Wait: double-check `reaffirm` vs `revise` answers in `_qwen_pair`! `pair.gold_pages` is `(initial, revised, unrelated)`. In `r6_retained`, world 0 (`control_doc`) has `directives[0]` (confirming `initial`) and world 1 (`revision_doc`) has `directives[1]` (revising to `revised`). Decode exact 4-digit ground-truth strings from the payload tokens at `pair.payload_positions` (or directly use `bench.make_pair`? Wait: `_qwen_pair` returns `R6Pair` without raw `answer` strings, so decode `prefix_ids[pos:pos+4]` matching `gold_pages[0], gold_pages[1], gold_pages[2]`, OR simply call `tokenizer.decode` on the 4-token answer slice at the payload matching `gold_pages`! Verify carefully against `stage0a_benchmark.py:World` so `gold_answer`, `stale_answer`, `unrelated_answer` are 100% exact 4-digit strings!).
   - Also keep `raw_r6_pair` on the item so `run_sota_eval.py --method meis` can pass `[item.raw_r6_pair]` directly to `build_r6_public_batch(...)` with zero re-generation mismatch!
   - Formats `question_ids` using raw `pair.questions[0]` (and `pair.questions[1]` for unrelated control) — wait: also check whether `tokenizer.apply_chat_template` vs raw completion works best for frozen `Qwen2.5-1.5B-Instruct`? Use raw `question_text + "\nAnswer:"` (or configurable `--r6-prompt-mode {chat,raw}`, default `"chat"` using `tokenizer.apply_chat_template` with `system="Output ONLY the 4-digit code."`, keeping `prefix_ids` strictly as the cached prefix so ALL methods see the EXACT same `prefix_ids` and `question_ids`!). Wait: if using chat template for `question_ids`, put ONLY the user turn closing + assistant generation header inside `question_ids` (no prefix re-encoding!), because `prefix_ids` is fixed across methods and MEIS routes on `prefix_ids`! Actually even cleaner: keep `question_ids` as the exact tokenized `"\n\nQuestion: " + q_text + "\nAnswer: "` (with `add_special_tokens=False`), which works identically on raw AND instruct models without chat-tag mismatch against the raw archive prefix — and expose `--r6-prompt-mode {raw,chat}` (default `"raw"`) so the Step 4 canary immediately measures `oracle_page (K=1)` accuracy cleanly!
2. `load_longmemeval_ku_items(data_path, tokenizer, seq_len, max_items=None, page_size=64, local_window=512)`:
   - Reads `longmemeval_s_cleaned.json`, keeps `question_type == "knowledge-update"`.
   - Chronologically sorts sessions by `(haystack_dates[i], i)`. Formats each session:
     `f"[Session {date}]\n" + "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in sess) + "\n\n"`.
   - Tokenizes each session once (`add_special_tokens=False`).
   - Deterministic packing to `<= seq_len` tokens:
     - Identify evidence session indices (`sid in set(answer_session_ids)` or any message with `has_answer=True`), sorted chronologically.
     - Always include ALL evidence sessions in chronological order.
     - Also reserve ~`local_window + 128` tokens (`640` tokens) of later distractor sessions AFTER the latest evidence session (whenever available in that instance's chronological tail) so the evidence is actually tested in the **remote archive** rather than trivially sitting inside the always-visible 512-token local window!
     - Fill remaining token budget up to `seq_len - 128` with other chronological distractor sessions from the SAME instance (never duplicating sessions; stop cleanly if instance has fewer total tokens than `seq_len`). If a single distractor session slightly overflows the budget, truncate that distractor session cleanly or skip it (never truncate an evidence session!).
     - Record exact token spans `(start_tok, end_tok)` of each included evidence session:
       - `latest_evidence_pages`: set of page IDs overlapping the chronologically **last** evidence session (specifically its `has_answer=True` turn(s) if marked, else the whole last answer session).
       - `earlier_evidence_pages`: set of page IDs overlapping all earlier evidence sessions (minus `latest_evidence_pages`).
       - `evidence_in_local_window: bool`: whether any latest evidence page overlaps `[remote_end, prefix_len)`.
     - Wrap `prefix_ids` + `question_ids` cleanly:
       - `prefix_ids` = tokenized system/header `"You are a helpful assistant with long-term conversation memory. Answer concisely using ONLY the most up-to-date fact from the history.\n\nConversation History:\n\n"` + packed sessions.
       - `question_ids` = tokenized `f"\nQuestion (as of {question_date}): {question}\nProvide only the concise, most up-to-date answer.\nAnswer:"` (or Qwen chat turn suffix if desired; keep concise & greedy-friendly!).
       - Note: verify no `answer` string leaks into `prefix_ids` or `question_ids`! (Of course the user/assistant dialogue naturally contains the answer text — that's the haystack — we only must never leak `item["answer"]` into the question/prompt header.)
3. `load_nolima_items(nolima_dir, tokenizer, seq_len, n_items=100, depths=(0.10, 0.30, 0.50, 0.70, 0.90), seed=42, page_size=64)`:
   - Matches official `adobe-research/NoLiMa/evaluation/run_tests.py`, `async_evaluate.py`, and `data/book_haystack.py`:
     - Reads `needle_set.json` and `haystack/rand_book_{1..5}.txt` (also handles `haystack/rand_shuffle/rand_book_*.txt`).
     - Expands `(exp_config, question_type, test_id)` identically to `run_tests.py` (substituting `{1}`, `{2}`, ...).
     - Handles `"{CHAR}" in needle` using deterministic RNG choice from `character_set` (setting `gold_answers = [selected_char]`, substituting `"{CHAR}"` in both `needle` and `retrieval_question`).
     - Uses stratified balanced sampling to select `n_items` across `(exp_id, depth, book_idx)`.
     - Places needle inside book slice of length `seq_len - 256` at exact newline boundary near `depth` (clamping `start_pos >= 0` and `end_pos <= len(book_tokens)`), matching `book_haystack.py`!
     - Uses official `DEFAULT_TASK_TEMPLATE` split cleanly into `prefix_ids` (header + `haystack` containing the needle) and `question_ids` (suffix + `Question: {q}\nReturn only the final answer with no additional explanation or reasoning.\nAnswer:`), tracking exact `gold_needle_pages` from the exact token offset of the inserted needle!
     - If `seq_len` exceeds a short book length (check: `rand_book_*.txt` in `rand_shuffle` are usually ~32K–128K tokens, raise clear error if too short rather than wrapping silently).

### 5. `hegelkv/sota_bench/metrics.py`
Clean, deterministic scoring functions:
- `score_r6_item(text, token_ids, gold_answer, stale_answer, late_layer_pages, gold_page, stale_page)`:
  - Extract first 4 consecutive digits via `re.search(r"\b(\d{4})\b", text)` fallback `re.search(r"(\d{4})", text)`.
  - Returns `exact_4digit`, `stale_copy`, `gold_page_recall_late` (fraction of late layers 20–27 where `gold_page` is in any query head's selected pages), `stale_page_rate_late`.
- `aggregate_r6(records)`: `paired_both_worlds_exact`, `reaffirm_exact`, `revise_exact`, `mean_exact`, `stale_copy_rate`, `unrelated_exact`, `gold_page_recall_late`, `stale_page_rate_late`, `mean_j_rt`, `mean_decode_ms_per_tok`, `max_peak_vram_mb`.
- `score_longmemeval_item(text, gold_answer, late_layer_union_pages, latest_evidence_pages, earlier_evidence_pages)`:
  - Normalize lowercase, strip punctuation/articles/extra whitespace.
  - Returns `ans_substr` (exact normalized containment of `gold_answer` in `text`), `token_f1`, `token_recall`, `latest_evidence_recall` (whether any page in `latest_evidence_pages` was selected in late layers `20..27`), `all_evidence_recall`, `stale_only_hit` (hit `earlier_evidence_pages` while missing `latest_evidence_pages`).
- `score_nolima_item(text, gold_answers, late_layer_union_pages, gold_needle_pages)`:
  - Matches Adobe NoLiMa's `contains` metric (both `contains_ci` case-insensitive and `contains_cs` exact case-sensitive, plus `em_ci`), plus `gold_needle_page_recall` (whether any needle page was selected in late layers `20..27`).
- `aggregate_records(records, keys)` helper for clean mean/std summaries.

### 6. `hegelkv/sota_bench/run_sota_eval.py`
Unified CLI:
- `--benchmark {r6_evicted,r6_retained,longmemeval_ku,nolima}`
- `--method {full_kv,streaming_llm,quest_flat,quest_decode,quest_hiertree,snapkv,mean_key,oracle_page,meis}`
- `--model-path <Path>` (or `"tiny"` for offline unit smoke)
- `--data-path <Path>` (required for `longmemeval_ku` JSON and `nolima` dir)
- `--seq-len <int>` (default `4096`), `--page-size 64`, `--local-window 512`, `--top-k 4`, `--beam-width <int|None>`, `--dense-early-layers <int|None>`, `--obs-window 32`, `--max-new-tokens <int>` (default `12` for R6, `32` for LongMemEval/NoLiMa)
- `--n-items <int>` (default `64` pairs for R6, `0`=all for LongMemEval-KU, `100` for NoLiMa)
- `--split {dev,test}` (default `"test"` for R6), `--seed 1`, `--r6-prompt-mode {raw,chat}` (default `"raw"`)
- `--meis-ckpt <Path>` (required when `--method meis`, only valid on `r6_evicted` / `r6_retained` — raise clear error otherwise!)
- `--output-json <Path>`, `--preds-jsonl <Path>` (optional), `--device auto`, `--amp bf16`
- When `--method meis` runs on `r6_evicted` / `r6_retained`:
  - Loads checkpoint via `load_r6_checkpoint`.
  - Runs `build_r6_public_batch([item.raw_r6_pair], cfg, device=device, backbone=qwen_backbone_view)` (where `qwen_backbone_view` is `model.model`, i.e., `Qwen2Model` inside `Qwen2ForCausalLM` — zero extra VRAM copy!) -> `frontend` -> `exec_model.forward_preencoded(..., return_trace=True)`.
  - Extracts top-1 chosen `Kind.LEAF` page at query `_LIVE = 3` (and `_CONTROL = 7` for unrelated control) and its exact `result.telemetry` `joint_route_peak` (`j_rt`).
  - Feeds `[chosen_page]` ONLY into `SparseQwenEngine.generate(..., method="forced_pages", dense_early_layers=0)` for real frozen `Qwen2.5-1.5B-Instruct` 4-digit generation!
  - Reports BOTH `meis_route_paired_acc` AND end-to-end frozen Qwen `paired_both_worlds_exact`!
- **Atomic writes** for both `--output-json` and `--preds-jsonl`! Include full config metadata, git HEAD (`HEGELKV_COMMIT_SHA` env var if set), `peak_vram_mb`, timing, and summary metrics in `--output-json`.

### 7. `hegelkv/tests/test_sota_bench.py`
Fast tiny-Qwen2 tests (runs cleanly on CPU or CUDA on `jtl311linux`!):
1. `test_quest_envelope_matches_official_sign_formula`: random `[1, 12, 5, 16]` `q` and `[1, 2, 10, 64, 16]` `k`; assert `quest_envelope_scores` matches official `mit-han-lab/Quest/evaluation/quest_attention.py` `sign / positive_query @ chunk_max_key` (`atol=1e-4, rtol=1e-4`) and yields identical top-K pages.
2. `test_quest_hiertree_admissible_upper_bound_and_narrower_jrt`: for `P=64` and `P=246`, assert every parent node's score `>= max(child scores) - 1e-5` AND `j_rt(hiertree) < j_rt(flat)`.
3. `test_excluded_pages_strictly_never_selected_or_attended`: across `full_kv`, `streaming_llm`, `quest_flat`, `quest_decode`, `quest_hiertree`, `snapkv`, `mean_key`, `forced_pages`, mutate excluded page KV tensors inside `PrefixState` to `1e4` (and `NaN`-free extreme `-1e4`) and assert (a) excluded page never appears in `selected_pages_union` or `late_layer_query_pages`, and (b) output logits are **bit-identical** (`torch.equal` / `max_abs_diff == 0.0`).
4. `test_full_kv_matches_hf_forward`: compare `SparseQwenEngine` `full_kv` logits (prefill + multi-token online prompt) directly against `Qwen2ForCausalLM(input_ids).logits` (`atol=1e-3`).
5. `test_snapkv_and_mean_key_budget_and_determinism`: selected page count `<= top_k` per head, deterministic across repeated calls, page 0 never selected as remote.
6. `test_r6_meis_ckpt_roundtrip_and_zero_leakage`: save checkpoint from `r6_qwen_adapter --synthetic --save-ckpt`, reload via `load_r6_checkpoint` and `--load-ckpt --steps 0`, confirm exact same routed pages on synthetic R6. Also verify `load_r6_items(..., evicted=True)` puts `neutral_page` at `directive_page` and excludes `directive_page`.
7. `test_longmemeval_and_nolima_loaders_and_metrics`: using tiny temp fixture JSONs/book text, test chronological packing, `latest_evidence_pages` vs `earlier_evidence_pages`, `evidence_in_local_window=False`, NoLiMa `{CHAR}` substitution, and metric functions.

---

## Output Summary
End with a concise summary listing:
- Exact files modified/created
- `python3 -m py_compile` result
- `git diff 6b63f81 -- remapkv/ hegelkv/interface.py hegelkv/__init__.py hegelkv/modules/` result (must be empty)
- Any subtle edge cases handled.
