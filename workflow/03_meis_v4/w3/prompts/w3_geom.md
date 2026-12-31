# MEIS v4 Wave 3 · Worker `w3_geom` (`layout.py` + `replay.py`)

Please work and respond strictly in **English**.

## Mission
Implement Wave 3 Track 7A (Crossed Write/Read RoPE + Gap-Bounded Geometry) and Track 7B (Partial-Layer Causal Replay + Remote-vs-Tail KV Activation Swap + 256-Scene Diagnostic Generator), per `workflow/03_meis_v4/attachments/MEIS_v4_wave3_dispatch.md` (§7.1–§7.2) and `hegelkv/v4/w3/contracts.py`.

## Exclusive File Ownership (DO NOT edit any other files!)
Create ONLY:
1. `hegelkv/v4/w3/layout.py`
2. `hegelkv/v4/w3/replay.py`
3. `hegelkv/tests/test_w3_geom_replay.py`
4. `workflow/03_meis_v4/w3/report_geom_replay.md`

## Hard Boundaries
- ZERO edits to `remapkv/`, `paper*/`, `phase*/`, `hegelkv/{interface.py,__init__.py,modules/,quotient/,sota_bench/,executor.py,train_eval.py,r6_qwen_adapter.py}`, existing `hegelkv/v4/*.py`, or `hegelkv/v4/w3/{__init__.py,contracts.py}`.
- Verify `git diff --name-only 744ff24 -- remapkv paper* phase* hegelkv/interface.py hegelkv/__init__.py hegelkv/modules hegelkv/quotient hegelkv/sota_bench hegelkv/executor.py hegelkv/train_eval.py hegelkv/r6_qwen_adapter.py` is empty before committing.
- Never monkey-patch frozen globals.

## Exact Requirements

### 1. `hegelkv/v4/w3/layout.py`
- Implement `build_layout(name, physical_indices, token_ids, next_position, *, accepted_context_limit=32768, prefix_version="v0", gap_cap_override=None) -> Layout` supporting all 9 layouts in `LAYOUT_NAMES`:
  - `A`: original physical donor KV, physical read (`write=phys, read=phys`)
  - `B_static`: original physical donor KV, compact read (`write=phys, read=compact`)
  - `C`: rebuilt KV, physical write & read (`write=phys, read=phys`)
  - `D`: rebuilt KV, compact write & read (`write=compact, read=compact`)
  - `X`: rebuilt KV, physical write & compact read (`write=phys, read=compact`)
  - `Y`: rebuilt KV, compact write & physical read (`write=compact, read=phys`)
  - `G64_G64`: gap-bounded (`gap_cap=64`) write & read
  - `P_G64`: physical write & gap-bounded (`gap_cap=64`) read
  - `Gsafe`: bounded write & read using `safe_gap_cap(len(phys), n_online, n_gaps, max_pos=accepted_context_limit, hard_cap=64)` (where `n_gaps` counts nonempty omitted gaps including virtual `-1` origin and final gap to `next_position`).
- Reuse `gap_positions` and `safe_gap_cap` from `hegelkv.v4.w3.contracts`.
- Implement single FP32 RoPE key rephasing `rephase_keys_fp32(k_write, write_positions, read_positions, *, inv_freq=None, cos_sin_fn=None, pre_rope_k=None, rope_theta=1000000.0)` implementing `K^{w->r} = R(p^r) R(p^w)^T K^w` (preferring `pre_rope_k` when provided to avoid round-trip error; keeping `V` unchanged; matching HuggingFace half-rotation `rotate_half` convention!). Support arbitrary explicit `(cos_table, sin_table)` for scaled RoPE.
- Implement `build_packed_b_static_kv(donor_k, donor_v, layout, **rope_kwargs)` rotating selected donor keys **once per KV head** (no online per-step rotation loop!).
- Implement `build_survivor_indices(prefix_len, selected_pages, *, page_size=64, sink_tokens=4, local_window=512, excluded_pages=())` ensuring disjoint strictly increasing union of sink, selected remote pages, and local tail, honoring excluded pages and the original cut.

### 2. `hegelkv/v4/w3/replay.py`
- Implement a clean, backend-agnostic causal prefix/suffix replay engine working with **both** HuggingFace `Qwen2ForCausalLM`-compatible models (inspect `model.model.layers`, `embed_tokens`, `norm`, `lm_head`, `rotary_emb`) **and** small synthetic/tiny CPU test transformers matching that exact interface (zero external downloads needed for tests!).
- Support:
  1. `capture_donor_state(model, prefix_ids, *, capture_boundaries=(), page_size=64)`: captures full lower/all KV plus optional pre-block layer-input residuals `H_b` (`layer_boundary` `b`, where `b`'s projection consumes `H_b`, so `b+1` is the first context-changed layer!).
  2. `reconstruct_prefix_kv(model, layout, *, donor_state=None, layer_boundary=0, pre_rope_capture=False, **rope_kwargs) -> dict`:
     - Handles `A` and `B_static` (packed original donor gather + one-shot `B_static` key rephasing).
     - Handles full causal refill (`layer_boundary=0`) for `C`, `D`, `X`, `Y`, `G64_G64`, `P_G64`, `Gsafe` with crossed write/read RoPE applied via single FP32 rotation when `write_positions != read_positions`.
     - Handles suffix partial-layer causal replay (`b=14, 21` for 28-layer 1.5B; `b=18, 27` for 36-layer 3B; exact `b == num_layers` must recover `A`!).
     - Records byte counts (gathered `H_b`, lower KV bytes, rebuilt KV bytes) and wall-clock/CUDA event timings.
  3. `decode_with_cache(model, kv_bundle, question_ids, *, layout, max_new_tokens=16, greedy=True)`: runs question + decode strictly in `layout.read_positions` / `query_start_read_pos` frame without mutating caller `donor_state` or `kv_bundle`.
  4. `swap_remote_tail_kv(donor_bundle, rebuilt_bundle, remote_mask, tail_mask)`: constructs all 4 physical-frame combinations (`orig/C` × `remote/tail`) for causal activation intervention testing, plus `reconstruct_tail_only(...)` helper.
  5. `generate_diag256_scenes(seed=401, seq_len=4096, page_size=64)`: disjoint 256-scene synthetic diagnostic suite (64 scenes × 4 cells: complete/incomplete × low/high distractor similarity, constant surviving token count via length-matched replacements, plus internal gap permutation helper & remote-to-tail-only gap compression helper).

### 3. Tests (`hegelkv/tests/test_w3_geom_replay.py`)
Must pass 100% on CPU (`python3 -m pytest -q hegelkv/tests/test_w3_geom_replay.py`):
- Eager tiny-prefix FP32 logit parity `<= 1e-4` comparing full/crossed layouts (`A`, `B_static`, `C`, `D`, `X`, `Y`, `G64_G64`, `P_G64`, `Gsafe`) against direct explicit-mask eager forward pass.
- Empty remote, missing final tail/excluded end page, no-gap identity, crossed keys round-trip (`w->r->w` FP32 max err `<= 1e-5`).
- Packed `A` exact parity vs original masked path.
- Layer-0 projection identity & `b == num_layers -> A` exact recovery & suffix replay `b < num_layers` parity vs manual layer-by-layer reference.
- **Dropped-token invariance**: mutating discarded prefix tokens leaves full `C` (`b=0`) strictly identical (`max diff == 0`), while `b > 0` records the expected residual sensitivity.
- 4-cell remote/tail KV swap exact block checks + `generate_diag256_scenes` returns 256 disjoint scenes with 64 per cell and matched survivor counts.
- No mutations of caller donor states.

## Completion
1. Run `python3 -m pytest -q hegelkv/tests/test_w3_geom_replay.py` and confirm 100% PASS.
2. Verify protected paths `0 diff vs 744ff24`.
3. Write concise English summary to `workflow/03_meis_v4/w3/report_geom_replay.md` listing API signatures, key test numbers, and any caveats.
4. Commit all owned files on your branch `w3/geom-replay` (do NOT merge or push).
