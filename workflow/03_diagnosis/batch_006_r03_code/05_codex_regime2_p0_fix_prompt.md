# Neon Surgical Harness Prompt — Fix All Tier-L Audit Findings (`P0-1, P0-2, P1-1..P1-3, P2-1..P2-2`) in `remapkv/regime2/`

Please respond strictly in **English**.

## 1. Context
Our independent read-only Tier-L Codex audit (`workflow/03_diagnosis/batch_006_r03_code/04_codex_regime2_tierL_audit.md`) verified that the core adapter, pre-norm pre-RoPE injection, all-layer prefix KV SHA-256 hashing, causal FP32 writer, shared residual injection, differentiable routing, split isolation, and oracle isolation ALL PASS — and uncovered **2 P0s, 3 P1s, and 2 P2s** that MUST be resolved cleanly before launching the pretrained `Qwen2.5-1.5B-Instruct` canary and Stage 0A pilot.

## 2. File Whitelist (STRICT)
- **ALLOWED to edit ONLY**:
  - `remapkv/regime2/rope_adapter.py`
  - `remapkv/regime2/stage0a_benchmark.py`
  - `remapkv/regime2/stage0a_runner.py`
  - `remapkv/tests/test_regime2_stage0.py`
- **STRICTLY FORBIDDEN to modify**: ANY file outside those 4 files (frozen `phase2_benchmark.py` SHA-256 MUST stay `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`).

## 3. Exact Fixes Required

### Fix `P0-1`: Honest Workload-Weighted FLOP Parity (`rope_adapter.py`, `stage0a_runner.py`, `test_regime2_stage0.py`)
1. Remove the misleading `1 online + 1 amortized prefix` surrogate in `adapter_resource_profile()`.
2. Report exact decomposed & workload-weighted FLOPs explicitly:
   - `trainable_params`
   - `online_adapter_flops_per_token` (exact per-online-token adapter FLOPs)
   - `prefix_write_flops_per_token` (exact per-prefix-token writer FLOPs; `0` for static `attuner_qlora`)
   - `total_request_adapter_flops(seq_len, online_tokens=32)` for BOTH `4096` and `16384` (`seq_len * prefix_write_flops_per_token + online_tokens * online_adapter_flops_per_token`)
   - `total_request_flops_with_backbone(seq_len, online_tokens=32)` (showing frozen backbone + adapter total compute).
3. **Recurrent-arm total-compute parity (`±8%`)**: Adjust `gdn_residual`'s inner dimension / projections slightly so ALL THREE recurrent arms (`remapkv`, `residual_recurrent`, `gdn_residual`) match within **`±8%`** on BOTH `trainable_params` AND `total_request_adapter_flops` at BOTH `4096` AND `16384` (fixing `gdn_residual`'s `-12.41%` gap at 16K!).
4. **Static Q-LoRA parity**: Keep `attuner_qlora` matched within **`±8%`** of `remapkv` on BOTH `trainable_params` AND `online_adapter_flops_per_token`, while explicitly flagging `static_zero_prefix_write_flops = True` (so static Q-LoRA is transparently documented as strictly cheaper on total adapter-only prefix FLOPs, never misrepresented as matching 16K prefix scan FLOPs!).
5. Update `stage0a_runner.py` parity verification AND `test_regime2_stage0.py` to enforce BOTH:
   - `trainable_params` and `online_adapter_flops_per_token` within `±8%` across all 4 trainable arms (`attuner_qlora`, `residual_recurrent`, `gdn_residual`, `remapkv`), AND
   - `total_request_adapter_flops` at BOTH `4096` and `16384` (`online_tokens=32`) within `±8%` across all 3 recurrent arms (`residual_recurrent`, `gdn_residual`, `remapkv`)!

### Fix `P0-2`: Complete Kill-Switch Enforcement in `evaluate_stage0a_gate()` (`stage0a_runner.py`)
1. Enforce ALL Turn-7 §4.1 state-destruction and evidence-tracking conditions inside `evaluate_stage0a_gate()`:
   - **Shuffled-state destruction**: shuffling donor state MUST remove `>= 50%` of the observed 16K advantage over the strongest matched competitive adapter (already checked — retain!).
   - **Zero-state destruction**: zeroing state (`remapkv_zero_state`) MUST ALSO remove `>= 50%` of the observed 16K advantage (fail closed with `STOP` if missing or `< 50%`!).
   - **Swapped-payload evidence tracking**: `swapped_payload_paired_exact` MUST be present and finite in `remapkv`'s 16K (and 4K) evaluation AND track the exchanged evidence (require `swapped_payload_paired_exact >= 0.85 * remapkv_paired_exact` — fail closed with `STOP`/`INVALID` if missing or below threshold!).
   - **Evidence-removed near-chance check**: `evidence_removed_exact` MUST be present and `<= 0.01` (`<= 1%`).

### Fix `P1-1` & `P2-2`: Strict Pilot Eligibility & Safe Missing-Key Handling (`stage0a_runner.py`)
1. Never raise `KeyError` on missing report metadata (`dtype`, `seeds`, `lambda_route`, `steps`, etc.) — return structured `{"verdict": "INVALID", "reasons": [...]}` cleanly!
2. Enforce strict pilot eligibility in `evaluate_stage0a_gate()` (when `require_pilot_eligibility=True`, default `True`):
   - At least `3` distinct training seeds per arm, strictly disjoint from Phase-II seeds `{11, 12, 13, 21, 22, 23, 24, 25}`;
   - Uniform positive routing supervision (`lambda_route > 0`) identical across all comparable sparse trainable arms (`attuner_qlora`, `residual_recurrent`, `gdn_residual`, `remapkv`);
   - Identical `steps`, `batch_size`, `eval_pairs`, `dtype`, `model_path` / model architecture across paired arms;
   - All 4 trainable arms present at both `4096` and `16384`.

### Fix `P1-2`: Real Trained-Run Prefix Hash & Primary-Split Oracle Verification (`stage0a_runner.py`)
1. Run `hash_prefix_kv` immutability verification directly during **trained evaluation passes** (recording `trained_eval_prefix_kv_immutable: bool` and `trained_eval_prefix_kv_checks: int` directly from trained model inference — NEVER merely inheriting from an untrained dev check!).
2. Run oracle-evidence reader competence verification on the **held-out test/primary panel** (and/or clearly tag split provenance `oracle_eval_split`, verifying `>= 85%` on held-out pairs rather than exclusively on dev examples!).

### Fix `P1-3`: Eliminate the Sham-Update Ordering Shortcut (`stage0a_benchmark.py`)
1. Fix the sham-update placement so selecting the last mentioned record tag CANNOT solve the task!
   - Balance sham-update placement **50% BEFORE** and **50% AFTER** the valid update directive in `revision_doc` (and in `control_doc` place a sham update **AFTER** the archive records on `>= 50%` of pairs, using record tag `[B2]` in the sham clause!).
   - Keep `control_doc` and `revision_doc` identical in archive prefix, with zero payload leakage anywhere in the post-archive suffix!
2. Add an explicit **anti-shortcut unit test** in `test_regime2_stage0.py` verifying that a naive "pick the last record tag mentioned in the document" heuristic achieves **`< 60%` paired accuracy** across `256` sampled pairs (proving negation/rejection interpretation is genuinely required!).

### Fix `P2-1`: Strengthen Split-Isolation & Leakage Tests (`test_regime2_stage0.py`)
1. Assert exact full template string disjointness (not just relation-name proxies), distractor-code non-overlap across `train`/`dev`/`test`, and comprehensive token-sequence non-leakage of both target and distractor payloads in post-archive suffixes.
2. Add explicit regression tests for EVERY fixed finding (`P0-1`, `P0-2`, `P1-1`, `P1-2`, `P1-3`, `P2-2`), including injecting zero-state no-drop, swapped-payload `0%`/missing, reused Phase-II seeds `21–23`, `lambda_route=0`, and missing `dtype` into `evaluate_stage0a_gate()` and asserting `STOP`/`INVALID`!

## 4. Verification Requirements
1. Run `/usr/bin/python3 -m pytest -q remapkv/tests/test_regime2_stage0.py` AND `/usr/bin/python3 -m pytest -q remapkv/tests/` (ALL tests must pass `100%`).
2. Verify `sha256sum remapkv/phase2_benchmark.py` equals `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98` and `git diff --stat` touches ONLY the 4 whitelisted files.
3. Do NOT commit or push; return exact updated resource parity table and test summary.
