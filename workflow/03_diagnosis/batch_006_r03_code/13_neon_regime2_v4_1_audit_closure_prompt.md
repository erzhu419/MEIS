# Neon Surgical Harness Prompt — Stage 0A v4.1: Close All Audit Findings (P0=0, P1=0, P2=0) + Fast PyTorch 2.5.1 Solver

Please read all instructions carefully and respond strictly in **English**.

## Objective
Close EVERY actionable finding from `workflow/03_diagnosis/batch_006_r03_code/12_codex_regime2_v4_audit.md` (`P0: 1`, `P1: 3`, `P2: 1` duplicate JSON keys) and accelerate `PrefixWriter` on cluster PyTorch 2.5.1 (`jtl110gpu`/`jtl110gpu2`) using exact Sherman-Morrison without regressing our verified **`100% @ 4K / 93.75% @ 16K`** pretrained `Qwen2.5-1.5B-Instruct` oracle competence.

## Strict File Whitelist (EDIT ONLY THESE 4 FILES)
1. `remapkv/regime2/stage0a_runner.py`
2. `remapkv/regime2/rope_adapter.py`
3. `remapkv/regime2/stage0a_benchmark.py`
4. `remapkv/tests/test_regime2_stage0.py`

### Forbidden Files (DO NOT TOUCH)
- `remapkv/phase2_benchmark.py` (frozen SHA-256 `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`)
- `remapkv/core.py`
- Any file outside the 4 whitelisted files above.

---

## Exact Required Changes

### 1. P0 Closure — Direct-Pilot Fail-Closed Enforcement on ALL Arms (`remapkv/regime2/stage0a_runner.py`)
Problem audited in `12_codex_regime2_v4_audit.md`:
- `evaluate_stage0a_gate()` skipped frozen arms (`dense_frozen`, `sparse_frozen`) before checking `prefix_kv_immutable`, `trained_eval_prefix_kv_immutable`, and `trained_eval_prefix_kv_checks`. Thus a direct pilot run with a failed `sparse_frozen` KV immutability check returned `verified=False` and `gate.decision="GO"`.

Required fix:
1. In `evaluate_stage0a_gate()`: validate `prefix_kv_immutable is True`, `trained_eval_prefix_kv_immutable is True`, and `trained_eval_prefix_kv_checks >= (8 if r["arm"] == "remapkv" else 4) * pairs` (when `type(pairs) is int and pairs > 0`, else `>= 1`) for **EVERY arm in `reports` (including `dense_frozen` and `sparse_frozen`)** BEFORE `if r["arm"] not in TRAINABLE_ARMS: continue`!
2. Also reject duplicate `(seq_len, seed, arm)` keys for frozen arms as well (not only trainable arms), and require `type(seq_len) is int` and `type(seed) is int` for all rows.
3. In `_run(args)`: mirror `_merge_reports()`'s final fail-closed guard — if `not verified and gate.get("decision") == "GO"`, override `gate = _gate_failure("unverified pilot metadata", "INVALID")`.

### 2. P1 #1 + P2 #1 Closure — Contradictory Verification Evidence & Duplicate JSON Keys (`remapkv/regime2/stage0a_runner.py`)
Problem audited in `12_codex_regime2_v4_audit.md`:
- `_verification_error()` accepted contradictory verification records where `prefix_kv_sha256_before != prefix_kv_sha256_after`, `stripped_exact > removal_limit`, or `zero_adapter_max_abs_diff > tolerance` whenever boolean flags were retained as `True`.
- `_merge_reports()` used default `json.loads`, allowing duplicate JSON keys (`"verified": false, "verified": true`) via last-key-wins.

Required fix:
1. In `_verification_error(reports, verification)`:
   - For every verification dict `v`:
     - **SHA-256 consistency**: if either `"prefix_kv_sha256_before"` or `"prefix_kv_sha256_after"` is present in `v`, require BOTH to be valid 64-char lowercase hex strings and `v["prefix_kv_sha256_before"] == v["prefix_kv_sha256_after"]` (else `_gate_failure("inconsistent verification prefix_kv SHA-256", "INVALID")`).
     - **Evidence removal consistency**: if `"stripped_exact"` or `"removal_limit"` is present in `v`, require `"stripped_exact"` to be in `[0, 1]`, `"removal_limit"` (if present) in `[0, REMOVAL_LIMIT + 1e-12]`, and `v["stripped_exact"] <= min(v.get("removal_limit", REMOVAL_LIMIT), REMOVAL_LIMIT) + 1e-12` (else `_gate_failure("inconsistent verification evidence removal metrics", "INVALID")`).
     - **Step-0 tolerance consistency**: if `"zero_adapter_max_abs_diff"` or `"tolerance"` is present in `v`, require `"tolerance"` to be finite in `[0, 1e-2 + 1e-12]` and `"zero_adapter_max_abs_diff"` to be a non-empty dict of dicts (`{"dense": ..., "sparse": ...}` covering `TRAINABLE_ARMS`) with every diff finite in `[0, tolerance + 1e-12]` (else `_gate_failure("inconsistent verification zero-adapter diff", "INVALID")`).
2. In `_merge_reports(paths)`:
   - Define `def no_duplicates(pairs): ...` as `object_pairs_hook` for `json.loads()` that raises `ValueError(f"duplicate JSON key {k!r}")` on any repeated key at any nesting level, so `_merge_reports()` catches it and returns a structured `"INVALID"` payload!

### 3. P1 #2 Closure — Exact FP32 QK Scoring & Unified FP32 Compact AV in Gathered `sparse_attention()` (`remapkv/regime2/rope_adapter.py`)
Problem audited in `12_codex_regime2_v4_audit.md`:
- Multiplying `grouped @ prefix_k.mT` in BF16 before `.float()` quantized attention scores to 7-bit BF16 mantissa, flipping 5/64 top-4 page selections vs the `84350cf` FP32-promoted QK baseline (`0.183` max context error).
- Split BF16 AV accumulation produced `0.015625` error (> `0.01` tolerance).

Required fix in `remapkv/regime2/rope_adapter.py`:
1. In `sparse_attention()`:
   - Promote Q and K to FP32 before the dot products, matching `84350cf` **exactly**:
     - `grouped_f = grouped.float()`
     - `prefix_scores = (grouped_f @ prefix_k.float().mT).view(batch, groups, per_group, time, prefix_len) * (dim ** -0.5)`
     - `online_scores = (grouped_f @ online_k.float().mT).view(batch, groups, per_group, time, online_len) * (dim ** -0.5)`
     - This preserves **0/64 changed top-4 page selections** vs `84350cf` in BOTH FP32 AND BF16!
   - Compute compact attention output in **FP32 accumulation** across the compact `<= 864` selected tokens (zero full-16K V multiply, zero 470 MB `torch.cat`!):
     - Keep `compact_weights` in FP32 (`softmax(-1)`), accumulate `context_f = (remote_w @ remote_v.float()) + (local_w @ local_v.float()) + (online_w @ online_v.float())` (or single concatenated compact `<= 864`-token `compact_w @ compact_v.float()`), then cast once at the end via `.to(v.dtype)`!
     - Because `compact_v` has `<= 864` tokens (not `16,409`), FP32 compact AV takes `< 0.1 ms` and matches the exact `84350cf` full-matrix FP32-QK reference to **`<= 1e-5` (FP32) and `<= 1e-2` (BF16)**!
2. In `test_regime2_stage0.py`:
   - Fix the differential reference function to use the **exact `84350cf` FP32-promoted QK formula** (`grouped.float() @ k.float().mT`), and add an explicit 4K & 16K BF16 differential test (matching Codex's audit probe: 12 query heads, 2 KV heads, head_dim 128, 32 queries, page_size 64, top_k 4, local_window 512) asserting **0 changed top-4 selections**, exact page score parity (`atol=1e-5`), and context `max_abs_diff <= 1e-2` in BF16 (and `<= 1e-5` in FP32)!

### 4. P1 #3 Closure — Eliminate ALL 3 Remaining Benchmark Shortcuts While Preserving >= 90% Pretrained 16K Oracle (`remapkv/regime2/stage0a_benchmark.py`)
Problems audited in `12_codex_regime2_v4_audit.md`:
1. **Archive position cue (`183/256` at 16K)**: `order = list(range(2, n))` was unshuffled, so record `3` (the inactive 3rd target slot) always sat at archive index 2 or 3.
   - **Exact fix**: Shuffle `order = list(range(2, n))` using `rng.shuffle(order)` BEFORE inserting `first` and `1 - first`!
2. **Directive colon-offset cue (`100%`) AND shorter-directive char/word/token length cue (`100%` on train & test)**:
   - Every official template started with a 25-char prefix before `:` while rejected templates put `:` elsewhere and were always 6–20 chars longer on `test` and `train`.
   - **Exact fix**:
     - Use an **identical neutral prefix** `"Notice: "` (colon at zero-based index **6**!) on **EVERY official AND EVERY rejected template across ALL 3 splits** (`train`, `dev`, `test`) — zero colon-offset asymmetry!
     - Within **EVERY split (`train`, `dev`, `test`)**, author the 2 official templates (`updates[0]`, `updates[1]`) and 2 rejected templates (`shams[0]`, `shams[1]`) so that:
       - `updates[0]` is **strictly shorter** (in character count, word count, AND Qwen2.5 token count!) than BOTH `shams[0]` AND `shams[1]`,
       - `updates[1]` is **strictly longer** (in character count, word count, AND Qwen2.5 token count!) than BOTH `shams[0]` AND `shams[1]`,
       - All 3 splits remain 100% template-disjoint (zero cross-split template overlap after replacing `{relation}`),
       - Semantics remain 100% unambiguous, clear English for `Qwen2.5-1.5B-Instruct` (using clear confirmation terms like `"officially confirmed ... active slot"` vs clear rejection terms like `"rejected proposal ... do not use"` / `"denied request ... not active"` / `"false rumor ... ignored"` — NEVER obscure or weaken the semantic distinction!).
       - Example for `test` (verify exact char, word, and Qwen2.5 token counts on all 3 splits!):
         - `updates[0]` (short, 10 words, ~61 chars): `"Notice: Project {name} officially confirmed active slot [{tag}]."`
         - `shams[0]` (mid-short, 13 words, ~74 chars): `"Notice: A request proposing slot [{tag}] for Project {name} was rejected."`
         - `shams[1]` (mid-long, 15 words, ~87 chars): `"Notice: Someone proposed slot [{tag}] for Project {name}, which was formally rejected."`
         - `updates[1]` (long, 18 words, ~108 chars): `"Notice: Following official review, the archive office confirmed that Project {name} now uses active slot [{tag}]."`
       - Apply the exact same `len(updates[0]) < len(shams[0]) <= len(shams[1]) < len(updates[1])` ordering (verified in chars, words, AND Qwen2.5 tokens for EVERY entity/slot!) to `train` and `dev` too!
       - Because `update_idx` (bit 4) and `sham_idx` (bit 5) are orthogonal, BOTH `"pick shorter directive"` and `"pick longer directive"` (by chars, words, OR Qwen tokens) achieve **EXACTLY `128/256 = 50.0%`** paired accuracy on `train`, `dev`, AND `test`!
3. **Initial notice `[Alpha]` single-world frequency bias**:
   - Replace the `[Alpha]`-only initial notices in `_NOTICES` with symmetric 3-slot initial notices (split-disjoint across `train`, `dev`, `test`, listing `[Alpha]`, `[Beta]`, and `[Gamma]` once each, e.g., `"Archive note: Project {name} maintains slots [Alpha], [Beta], and [Gamma]."`), so NO single-world tag-frequency heuristic can ever break ties toward `Alpha`!
   - Update `_HEADER` cleanly if needed (`"Follow ONLY officially confirmed notices to look up 4-digit numeric codes by slot name in the archive; ignore rejected requests and false rumors.\n"`).

### 5. Fast Exact PyTorch 2.5.1 `PrefixWriter` via Sherman-Morrison (`remapkv/regime2/rope_adapter.py`)
Context: On `jtl110gpu`/`jtl110gpu2` (`torch 2.5.1+cu121`), `torch.cuda._compile_kernel` does not exist, so `PrefixWriter` fell back to 512 cuSOLVER `cholesky_ex` + `2× solve_triangular` calls (`506 ms` forward + `~506 ms` backward per 16K world!).
Required optimization:
- Since `PrefixWriter` runs `rho = 1.0`, `lambda_g = 1.0`, $G_0 = 0$, $G_{t+1} = G_t + \alpha_t k_t k_t^\top$, we have the **exact algebraic Sherman-Morrison identity** for $P_t = (G_t + I)^{-1}$:
  - $P_0 = I_{32}$ (store $P$ in `torch.float64` — only `B × 32 × 32 × 8 = 8 KB`!! — so 512 sequential rank-1 updates have ZERO floating-point drift, `< 1e-13` vs exact Cholesky!).
  - At each step $t$:
    - `k64 = key.double()`
    - `y = (P @ k64.unsqueeze(-1)).squeeze(-1)` (exact $(G_t + I)^{-1} k_t$!)
    - `k_dot_y = (k64 * y).sum(-1)`
    - `norm_sq = k64.square().sum(-1)`
    - `support = (norm_sq - k_dot_y).clamp_min(0).minimum(norm_sq).float()`
    - Call `core.mode_s_transition(...)` identically as before (getting `M, G, alpha, ...`).
    - Update `P`:
      - `a64 = alpha.double()`
      - `scale = a64 / (1.0 + a64 * k_dot_y).clamp_min(1e-12)`
      - `P_next = P - scale[:, None, None] * y.unsqueeze(-1) * y.unsqueeze(-2)`
      - `P_next = 0.5 * (P_next + P_next.mT)`
      - `P = torch.where((alpha == 0)[:, None, None], P, P_next)`
    - Notice: autograd differentiates cleanly through `P` and `support` with ZERO cuSOLVER calls, ZERO host sync, ZERO custom CUDA compiler, and works identically on PyTorch 2.5.1, PyTorch 2.8, CPU, and CUDA!
- Keep `core.cached_solve32` path when `hasattr(torch.cuda, "_compile_kernel")` OR use FP64 Sherman-Morrison as the fallback on PyTorch 2.5.1 (and verify with a unit test over **512 blocks** that forward `(M, G)` AND backward gradients w.r.t. ALL `PrefixWriter` parameters match exact Cholesky `_support(G, key)` to `atol=1e-5`!).

---

## Verification Requirements (MUST RUN AND REPORT EXACT NUMBERS)
1. Run full `remapkv` pytest suite with CUDA (`pytest -q remapkv/tests/test_regime2_stage0.py` and `pytest -q remapkv/tests/`).
2. Verify ALL anti-shortcut checks across 256 pairs on `train`, `dev`, `test` at 4K and 16K (including the NEW heuristics from `12_codex_regime2_v4_audit.md`: colon-index heuristic, shorter-by-chars/words/tokens heuristic, archive-position heuristic, single-world frequency heuristic, optimal 27-mapping rejected-tag inversion, last/first tag heuristics — ALL `<= 55%` / `<= 30%`!).
3. Verify `4K` & `16K` BF16 gathered `sparse_attention()` has **`0/64` changed top-4 selections** and **`max_abs_diff <= 1e-2`** vs the exact `84350cf` FP32-promoted-QK reference.
4. Verify **512-block** FP64 Sherman-Morrison `PrefixWriter` matches Cholesky `_support` forward + backward to `<= 1e-5`.
5. Verify `sha256sum remapkv/phase2_benchmark.py` == `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98` and `git diff --name-only` lists ONLY the 4 whitelisted files.
6. Do NOT commit or push; report all exact metrics concisely in English.
