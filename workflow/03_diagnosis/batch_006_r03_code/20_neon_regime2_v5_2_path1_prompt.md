# Neon Surgical Harness Prompt — Stage 0A v5.2 (Audit Repairs + `v5.2_evicted` Path-1 Feasibility Protocol + Smooth Gate + Longitudinal Telemetry)

Please respond strictly in **English**.

## Mission
Implement **Stage 0A v5.2** (Turn-9 `6.3 Astra Pro` CONDITIONAL GO authorization: all 5 v5.1 audit repairs + expanded symmetric zero-shortcut templates + `v5.2_evicted` dual-prefill causal protocol + smooth magnitude-matched writer gate + longitudinal per-block admission/gradient telemetry + Turn-9 §7.2 feasibility gate) so we can immediately run the authorized **4-GPU 2×2 factorial (`E0..E3` + `C0` evicted integrity control, `seed 78`, 4K, 250 steps, 64 balanced dev pairs)**.

## Strict File Whitelist & Frozen Guards
- **Modify ONLY these 4 files**:
  1. `remapkv/regime2/rope_adapter.py`
  2. `remapkv/regime2/stage0a_benchmark.py`
  3. `remapkv/regime2/stage0a_runner.py`
  4. `remapkv/tests/test_regime2_stage0.py`
- **HARD BAN**:
  - Do NOT modify `remapkv/core.py` (SHA-256 MUST stay `11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76`).
  - Do NOT modify `remapkv/phase2_benchmark.py` (SHA-256 MUST stay `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`).
  - Do NOT modify any archived `remapkv/runs/` JSONs or frozen MEIS v1 directories.
  - Do NOT commit, push, or launch remote cluster jobs (Neon handles git/sync/audit/dispatch).

---

## Detailed Engineering Specification

### 1. Benchmark v5.2 Repairs (`remapkv/regime2/stage0a_benchmark.py`)
1. **Eliminate ALL 3 Turn-9 `P0-A` Lexical Shortcuts (Zero-Shortcut Symmetric Templates)**:
   - Replace the asymmetric `F3a` templates (`"and"`, `"active"/"valid"`, `"now"` position all scored 100%) with **structurally identical two-clause symmetric templates**:
     - Order 0 (approved-first): `"Update for Project {e}: {V_o} is {pos} now. {V_r} is {neg} now.\n"`
     - Order 1 (rejected-first): `"Update for Project {e}: {V_r} is {neg} now. {V_o} is {pos} now.\n"`
     *(where `{V_o}` and `{V_r}` are full vault strings like `Locker Torrent`, `Cabinet Harbor`, `Vault Ridge` — verify exact word count and exact Qwen2.5 token count are IDENTICAL across BOTH orders and across ALL verb pairs!)*
   - Use **split-disjoint single-Qwen-token verb pairs** `(pos, neg)` across `train`, `dev`, `test` — **already live-verified against official `Qwen2.5-1.5B-Instruct` tokenizer (`tok=(1,1)` and exact `17` Qwen tokens for BOTH orders!)**:
     - `train`: `("approved", "rejected")`, `("selected", "declined")`
     - `dev`: `("accepted", "excluded")`, `("confirmed", "dismissed")`
     - `test`: `("adopted", "dropped")`, `("enabled", "disabled")`
   - **Verified Archive Code Tokenization on `Qwen2.5-1.5B-Instruct`**: `'-> 8804\n'` tokenizes as 7 tokens `['->', ' ', '8', '8', '0', '4', '\n']` and `'-> 0000\n'` tokenizes identically as 7 tokens `['->', ' ', '0', '0', '0', '0', '\n']` (whereas `'XXXX'` / `'----'` collapse into 3–4 tokens!). Therefore, for `redact_archive_payloads_for_writer` (and `strip_evidence_payloads`), replace the 4 digit token IDs directly at token-ID level with 4 copies of a single fixed non-code placeholder token (e.g., `tok.encode("0", add_special_tokens=False)[0]` while explicitly excluding `"0000"` from the codebook, OR reuse the exact token-level mask already used by `strip_evidence_payloads` so exact token counts & page boundaries are 100% preserved for BOTH `Qwen2.5` and `TinyTokenizer`!).
   - Verify EVERY single-world non-semantic rule on anonymized vault mentions (`{V1}`, `{V2}`) scores **exact 50% (chance)**:
     - punctuation count & positions (colon, comma, period),
     - word count & token count,
     - presence/position of EVERY function word (`Update`, `for`, `Project`, `is`, `now`, `and`, `active`, `valid`, etc.),
     - clause lengths and mention order!
   - Keep `confirmed_span` and `rejected_span` accurate half-open token spans matching the exact approved clause and rejected clause.
   - Independently randomize (and balance `50/50` in aligned 32- and 64-pair blocks):
     - directive clause order (`approved-first` vs `rejected-first`),
     - which verb pair is chosen within split,
     - `init_span` entity order (50% target project first, 50% unrelated project first — fixing Turn-9 §2 `P0-B` entity-order leak!),
     - `same_rejected` vs `distinct_rejected` / near vs far directive placement / control vs revision vault roles.
   - Note on `composition_oracle`: Keep the v5.1 unique-vault archive (`Vault {name} -> {code}\n`) and post-archive 1-vault `init_page` strictly BEFORE `directive_page` so `Qwen2.5-1.5B-Instruct` retains `copy_oracle >= 85%` (`>= 55/64`) and `composition_oracle >= 60%` (`>= 39/64`, ideally `>= 70%`) on BOTH `dev` and `test`!

2. **Fix `P1-1` (Archive-Half Placement Heuristic)**:
   - Remove the forced opposite-half constraint between initial and revised active vaults!
   - Place all 3 target candidate vaults and 3 unrelated candidate vaults symmetrically across archive record slots (allowing same-half placements while balancing active-record position strata marginally across balanced 32/64-pair blocks).
   - Add an explicit regression test proving the combined single-world prior-half heuristic (select first directive mention unless non-prior in prior's half) scores near chance (`<= 56%` on 64-pair panels and `<= 55%` on 256-pair panels)!

3. **Add `v5.2_evicted` Benchmark Builders (`remapkv/regime2/stage0a_benchmark.py`)**:
   - Add clean helper(s) for **Branch A (neutral decoder-visible prefix `X_safe`)**, **Branch B (redacted-archive writer prefixes `X_w^writer`)**, and **Turn-9 §5.3 Fresh-Payload Rebinding**:
     - `make_neutral_directive_pair(pair, tokenizer)` (or fields/methods on `CounterfactualPair`): replaces the directive span/page `directive_start..directive_end` with neutral prose filler of the **EXACT same token count** (preserving exact page boundaries, exact sequence length, and exact RoPE positions of all other tokens!), producing identical `prefix_ids` for both worlds! Assert `safe_ctrl.prefix_ids == safe_rev.prefix_ids`.
     - `redact_archive_payloads_for_writer(pair, tokenizer)`: replaces ALL archive 4-digit codes (all 16/32 archive records, NOT just the 2 target codes!) with an identical fixed neutral placeholder of the **EXACT same token count** (e.g., `"0000"` or `"XXXX"` with exact 4 tokens matching Qwen's 4-digit tokenization — verify exact token length preservation!), preserving all vault names, entity names, `init_page`, `directive_page`, and filler positions. Assert NONE of the original 4-digit answer codes (`control.answer_ids`, `revision.answer_ids`, `unrelated_answer_ids`) appear anywhere in the writer prefix!
     - `rebind_archive_payloads(pair, tokenizer, rng_seed)` (Turn-9 §5.3 **Fresh-Payload Rebinding**): independently resamples EVERY archive record's 4-digit code to brand-new valid split-consistent 4-digit codes (disjoint from all original codes in the pair!), updating `answer_ids`, `stale_ids`, and `unrelated_answer_ids` to the NEW codes while keeping exact token counts, exact page boundaries, and all vault/entity/directive tokens identical!

### 2. Smooth Magnitude-Matched Writer Gate & Hard Evicted Page Masking (`remapkv/regime2/rope_adapter.py`)
1. **Smooth Magnitude-Matched Writer Gate (`writer_gate: Literal["hard", "smooth"] = "hard"`)**:
   - Keep `remapkv/core.py` **100% UNCHANGED**!
   - Add `writer_gate: str = "hard"` parameter to `PrefixWriter`, `_Adapters`, and `RopeAdapter` (default `"hard"` so all existing v4/v5 tests remain backwards-compatible!).
   - When `writer_gate == "hard"`: preserve exact existing `core.mode_s_transition(..., tau=0.4)` behavior.
   - When `writer_gate == "smooth"`: implement the Turn-9 §6.1 magnitude-matched smooth transition directly in `rope_adapter.py` (reusing `core.guarded_directional_innovation`, `core.frobenius_project`, and the exact Mode-S state update):
     - Compute `support`, `prediction = (M @ key.unsqueeze(-1)).squeeze(-1)`, `response = prediction.norm(dim=-1)`, `innovation = core.guarded_directional_innovation(prediction, value)`.
     - Compute `admit_logit = self._admit(logit, support, response, innovation)`.
     - Compute **`alpha = (admit_logit - math.log(5.0)).sigmoid()`** (masked to `0` ONLY when `~valid`), matching `alpha_smooth(0) = 1/6 == alpha_hard(0)` with strictly positive gradient everywhere!
     - Apply the exact Mode-S delta update (`M_next = M + (alpha * (value - prediction)).unsqueeze(-1) * key[:, None]`, `G_next = G + (alpha[:, None] * key).unsqueeze(-1) * key[:, None]`, followed by Sherman-Morrison `P` update and `core.frobenius_project(M_next, 16.0)`).
   - **CRITICAL**:
     - Apply `writer_gate` consistently in **BOTH** `_inverse_steps()` (PyTorch 2.5 Sherman-Morrison + CUDA Graph path) **AND** the Cholesky/eager loop (`cached_solve32` path on PyTorch 2.7/2.8)!
     - Include `self.writer_gate` in the CUDA Graph capture cache key (`self._graphs`) AND in `WriterDiagnostics` (also return `pre_gate_logits` alongside `alpha` in `WriterDiagnostics` so longitudinal telemetry can report pre-gate logits!).
     - Ensure Step-0 zero-adapter equivalence (`0.0` max abs diff) still holds for BOTH `writer_gate="hard"` and `writer_gate="smooth"`.

2. **Common-Future Writer Splicing & Hard Evicted Page Exclusion (`RopeAdapter`)**:
   - Add `excluded_pages: torch.Tensor | None = None` (or `set[int] | Sequence[int] | None`) support cleanly to `RopeAdapter.forward()` and `sparse_attention()`:
     - When `excluded_pages` is provided (e.g., `[world.directive_page]`), mask those page indices to `-inf` **BEFORE** top-$K$ page ranking AND exclude them from `sparse_attention` fine attention AND verify they are excluded from `training_loss()` eligible remote pages!
     - Ensure `excluded_pages` NEVER compacts or alters RoPE position IDs of any remaining token!
   - Add an efficient, exact **`prefill_evicted_pair()`** (or `build_evicted_pair_inputs()`) helper on `RopeAdapter` implementing Turn-9 §5.2's dual-prefill common-future isolation:
     - **Branch A (`X_safe`)**: Prefill `safe_prefix_ids` ONCE -> returns a single `PrefilledPrefix` (or two views sharing the **exact bitwise-identical** `prefix_kv` — verified via `hash_prefix_kv`!).
     - **Branch B (`X_w^writer` with Common-Future `F_2`)**:
       - Let `dir_start_tok = directive_page * page_size` and `dir_end_tok = (directive_page + 1) * page_size` (exact full directive page!).
       - Prefill the shared redacted prefix `redacted_ctrl[:dir_start_tok]` ONCE -> yields shared writer hidden states `h_pre` and shared KV cache.
       - Continue ONLY from `dir_start_tok` along three short branches:
         1. Neutral continuation `redacted_safe[dir_start_tok:]` -> yields **common-future post-directive writer hidden states** `h_post_common = h_neutral[page_size:]` (zero archive codes, zero directive content!).
         2. Control directive page `redacted_ctrl[dir_start_tok:dir_end_tok]` (64 tokens!) -> `h_dir_ctrl`.
         3. Revision directive page `redacted_rev[dir_start_tok:dir_end_tok]` (64 tokens!) -> `h_dir_rev`.
       - Assemble `writer_hidden_ctrl = cat([h_pre, h_dir_ctrl, h_post_common], dim=1)` and `writer_hidden_rev = cat([h_pre, h_dir_rev, h_post_common], dim=1)`.
       - Discard all writer-branch KV caches immediately! Return `(safe_host, writer_hidden_ctrl, writer_hidden_rev)`!
       - **Verify exact invariance**:
         - `writer_hidden_ctrl[:, :dir_start_tok] == writer_hidden_rev[:, :dir_start_tok]` (bitwise identical before directive page!),
         - `writer_hidden_ctrl[:, dir_end_tok:] == writer_hidden_rev[:, dir_end_tok:]` (bitwise identical common-future after directive page!),
         - ONLY the 64-token directive page differs in `writer_hidden`, and `safe_host.prefix_kv` is **bitwise identical** across control and revision with ZERO directive tokens!

### 3. Runner, Longitudinal Telemetry, v5.2 Fixes & Turn-9 Feasibility Gate (`remapkv/regime2/stage0a_runner.py`)
1. **CLI Flags**:
   - Add `--directive-kv {retained,evicted}` (default `"retained"`).
   - Add `--writer-gate {hard,smooth}` (default `"hard"`).
   - Add `--allow-unverified-oracle` (store_true, default `False`; allows tiny offline fixture tests where random weights fail pretrained oracle thresholds, while real `--model-path != "tiny"` runs enforce oracle competence!).
   - Keep `--smoke` / `--pilot` / `--verify-only` / `--merge-reports` clean and backwards-compatible, AND add `--evicted-screen` (or evaluate Turn-9 §7.2 feasibility gate automatically when `directive_kv == "evicted"` and `mode == "smoke"`!).

2. **Fix `P1-2`, `P1-3`, `P1-4`**:
   - **`P1-2` (Fixed 32-Pair Training-Set `mean_state`)**: Pass `train` panel into `_evaluate()` and compute `mean_state` from **32 predetermined training pairs** (`train(0..min(32, ...))` using the final checkpoint, `mean_state_source = "train_32_pairs"`), applying the same `directive_kv` branch (`retained` vs `evicted`) used for training/eval!
   - **`P1-3`**:
     - Enforce `copy_oracle >= 0.85` and `composition_oracle >= 0.60` before training on non-tiny models (unless `--allow-unverified-oracle` is explicitly passed!). Note: per Turn-9 §7.2, when `directive_kv == "evicted"`, the two oracle checks are still run on the **accessible-directive** pair as independent competence diagnostics, and NEVER feed the evicted arms!
     - Run trained `evidence_removed_exact` on **ALL** trainable arms including `C0 = attuner_qlora` (move outside the stateful-only branch!).
     - Add dedicated **`evaluate_stage0a_screen_gate()`** and **`evaluate_evicted_feasibility_gate()`** (Turn-8 §6.3 for retained screen; Turn-9 §7.2 for evicted feasibility screen!) and return it cleanly under `screen_gate` (keeping `gate` intact for pilot / `--merge-reports` backwards compatibility!).
   - **`P1-4`**: In `_verification_error()`, **fail closed** (`return _gate_failure(...)`) if `request_parity_by_arm` is missing or does not explicitly certify `True` for a recurrent pilot candidate (no optional bypass!).

3. **Longitudinal Per-Block Telemetry (Turn-9 §1.2)**:
   - During `_train()`, at checkpoints `steps_to_log = {0, 1, 5, 10, 25, 50, 100, args.steps}` (filtered to `<= args.steps`), record a compact telemetry snapshot on a fixed dev probe pair (`dev(0)` control & revision):
     - Per-region (`sink`, `init_binding`, `archive`, `directive`, `filler`, `all`) mean pre-gate logit, mean admission `alpha`, and active fraction (`alpha > 0`),
     - `within_pair_delta_M_frob`, `mean_M_frob`,
     - `static_delta_q_norm` and `dynamic_delta_q_norm` (for hybrid arms; total `delta_q_norm` for non-hybrid),
     - `writer_grad_norm` and `read_grad_norm` (recorded right after backward at logged steps `>= 1` before `optimizer.step()`),
     - Running mean training loss over the window since last log (and for `evicted` `C0`, mean paired-batch loss to verify the Turn-9 §3 `>= 0.129965` anti-leak floor!).
   - Store this list under `telemetry_trajectory` in the arm report JSON!

4. **Turn-9 §5.2 Anti-Cheating Invariants & §5.3 Stronger Evidence-Dependence Tests (When `directive_kv == "evicted"`)**:
   - Assert & record in report JSON:
     - `evicted_kv_identical_across_worlds`: `True` (verified bitwise SHA-256 match of `X_safe` prefix KV between control and revision on pair 0 and fingerprint match on every pair!).
     - `evicted_directive_page_excluded`: `True` (verify `world.directive_page` never appears in any layer's top-$K$ selected pages!).
     - `evicted_writer_redacted_no_answer_codes`: `True` (verified zero original 4-digit codes in writer prefix!).
     - `evicted_common_future_identical`: `True` (verified bitwise identical writer hidden states outside `directive_page`!).
     - `paired_swap_pred_exchange_rate`: fraction of worlds (`2 * eval_pairs`) where swapping `(M_C, M_R)` produces **exact prediction permutation** (`swapped_C == orig_R` and `swapped_R == orig_C`; MUST be `1.0` = `128/128` under exact eviction!).
     - `fixed_state_archive_redacted_exact`: hold original `M_w` FIXED, decode on archive-redacted `X_safe`, measure fraction predicting original answer (Turn-9 §7.2: `<= 1/128`!).
     - `fresh_payload_rebinding_exact`: hold original `M_w` FIXED, decode on `rebind_archive_payloads(pair)` `X_safe` with freshly resampled 4-digit codes, measure paired exact accuracy against the NEW codes (Turn-9 §7.2: `>= 85%` of original `both_worlds_exact`!).
     - For state-blind `C0` / zero-state / train-mean-state under `evicted`: assert `both_worlds_exact == 0.0` (exact zero!) and check `mean_paired_train_loss >= 0.129965 - 1e-4` for `C0`!
   - Also keep `decode_ms_per_tok` clean by recording trace outside or documenting overhead cleanly.

---

## Mandatory Verification Before Finishing
1. Run `pytest -q remapkv/tests/test_regime2_stage0.py` AND full `pytest -q remapkv/tests/` (on CUDA if available). Add thorough unit tests covering:
   - All 3 Turn-9 `P0-A` lexical shortcuts (`"and"`, `"active"/"valid"`, `"now"` position) + punctuation/clause/anonymized-mention shortcuts scoring exact 50% on train/dev/test.
   - `P1-1` combined prior-half archive heuristic scoring near chance (`<= 56%`).
   - `P1-2` `mean_state_source == "train_32_pairs"`.
   - `P1-3` trained `C0` `evidence_removed_exact` + dedicated screening & evicted-feasibility gate tests.
   - `P1-4` fail-closed `C3` missing `request_parity_by_arm` rejection.
   - Smooth gate `alpha_smooth(0) == 1/6`, exact parity between Sherman-Morrison CUDA Graph path and eager/Cholesky path (`< 1e-6`), positive gradient even at `logit = -2.0` (unlike hard gate `0.0`), Step-0 `0.0` diff for both `hard` and `smooth`.
   - Exact `v5.2_evicted` invariants: bitwise identical `X_safe` KV across worlds, `directive_page` excluded from top-$K$ and routing loss (`0` grad on `directive_page`), bitwise identical common-future writer hidden states, `0/N` paired accuracy for `C0`/zero/mean state, `100%` exact prediction exchange under paired swap, `C0` paired batch loss `>= 0.129965`, fixed-state archive redaction & fresh-payload rebinding mechanics, longitudinal telemetry at steps `{0, 1, ...}` including `sink` and `init_binding`.
   - Overfit sanity check on a tiny 2-pair synthetic evicted fixture confirming smooth-gate `remapkv_hybrid` CAN learn `100%` paired accuracy + `100%` fresh-payload rebinding when `directive_page` is evicted (proving gradients flow cleanly end-to-end from query loss through `PrefixWriter`!).
2. Verify `git diff --check`, `git diff --name-only` (ONLY the 4 whitelisted files), and exact SHA-256 hashes of `remapkv/core.py` and `remapkv/phase2_benchmark.py`.
3. Provide a concise English summary report covering every implemented item, exact test counts, and any subtle caveats.
