# Turn-13 Neon Triage & Execution Plan — Reopening Regime 2 (`CausalKVBind-W16` Stage C → Stage D)

- **Date**: 2026-12-29
- **HEAD Reviewed**: `2fbeee52df8e9633bcefd37151c15d2b26767774` (`origin/meis-v2-concentric-kv`)
- **Inputs**:
  - Turn-13 `6.3 Astra Pro` (max) review: `workflow/03_diagnosis/batch_006_r03_code/33_web_turn13_diagnosis.md` (`elapsed_sec=595.2s`, `model_downgrade_suspected=false`, `attachment_download_failed=false`)
  - Standalone read-only verifier: `workflow/03_diagnosis/batch_006_r03_code/attachments/turn13/Turn13_KVBind_Readback.py` — independently executed locally (`exit 0`, reconciled 82/82 panels, 6,336 rows, 288 distinct items, 8/8 JSONL SHA-256, 5/5 frozen-file SHA-256).
  - Prior Tier-L Codex audit: `workflow/03_diagnosis/batch_006_r03_code/33_codex_kvbind_v4_tierL_audit.md` (`PASS_P0_ZERO`).

## 1. Strategic Verdict & Alignment

**ADOPT Turn-13 `CONDITIONAL GO` in full.**
- Reopen Regime 2 as a **positive scientific result** and upgrade the manuscript to a **Two-Regime ReMapKV paper** (working title: *"ReMapKV: Selective Address Revision over Immutable Long-Context Evidence"*, target mix ~60% Regime 1 native architecture/mechanism, 30% Regime 2 pretrained transfer, 10% evaluation methodology & failure analysis).
- Maintain strict claim discipline: Regime 1 carries the 5-seed comparative architectural superiority claim (`A4 > A3/A2/A7` on `residual_contention`, `+5.02/+7.35 pp` vs `A3`, `+9.01/+17.36 pp` vs `A2`); Regime 2 carries the **frozen pretrained immutable-KV associative address-transport feasibility** claim (with `a2_gdn` retained honestly and evaluated for noninferiority `-3 pp` margin as well as separate Gate D3 superiority `+5 pp`).
- Preserve ALL 5 frozen files and historical pilot scripts (`pilot_causal_kvbind_full.py`) bit-for-bit untouched; keep `test` split strictly sealed until Stage C passes all continuation criteria AND an independent read-only Codex `gpt-6.3-astra @ ultra` audit passes with `P0 = 0` on the frozen Stage D checkpoints.

## 2. Point-by-Point Triage of Turn-13 Findings

| Item | Turn-13 Finding / Requirement | Neon Verdict | Action in Production Promotion |
| :--- | :--- | :--- | :--- |
| **P1-01** | `balanced_routing` reported from final ckpt inside best-ckpt tables | **ADOPT** | Compute `balanced_routing` inside each checkpoint's own panel summary carrying its `checkpoint_sha256` & `checkpoint` label; designate fixed step-1,200 `final` as primary endpoint. |
| **P1-02** | `ABL3` (`exchangeable-only`) had 8 crossed validation docs in checkpoint selection | **ADOPT** | Support `val_crossed=0` cleanly in `kvbind_runner.py` and repeat `a4_wy` exchangeable-only at fixed step 1,200 with zero crossed validation in Stage C Mechanism Pack. |
| **P1-03** | Exploratory fair slot/A3 & 8-seed stress ledgers omitted from `2fbeee5` | **ADOPT** | Supersede cleanly via full SHA-256-archived `.json` + `.jsonl.gz` Stage C & Stage D ledgers from promoted production modules. |
| **P1-04** | Withdraw overbroad single-cause claims for `h_12` geometry / `W=1` / `L_qdiv` | **ADOPT** | Enforce exact Turn-13 Section 7 claim boundaries in `ROADMAP.md` and manuscript; disclose grouped-question structural supervision of `L_qdiv`. |
| **Q2 — `slot_memory`** | Original `/sqrt(64)` scaling caps 8-slot softmax `p_max <= 0.155`; upgrade mandatory | **ADOPT** | Upgrade to **temperature-corrected chunk-assigned EMA slot memory**: `K=8`, `s_w = s_r = 8.0` init, independently learnable log-scales clamped `[1, 64]`, identical chronological EMA & schedule, plus total vs readable state-scalar accounting. |
| **Q2 — `a3_residual`** | Random `std=0.02` init forces learning inverse projection from scratch; aligned init mandatory | **ADOPT** | Upgrade to **aligned residual control**: `U_0 = W_addr^T` (orthonormal), trainable `U` + positive learnable `beta` (init `1.0`), `z = RMSNorm(pooled)`, `z' = z + beta * RMSNorm(U r)`, `r_A3 = signed_norm(W_addr(RMSNorm(z')))`; log learned `beta` and norm ratios. |
| **Q3 — `a2_gdn`** | Mandatory `b_0 = 9.5`; withdraw unverified `gamma -> 1` claim until decay telemetry logged | **ADOPT** | Log $D_{a:b} = -\sum \log \gamma_t$ and $R_{a:b} = e^{-D_{a:b}}$ across intervals (`init_to_query`, `directive_to_query`, `upd1_to_upd2`, `filler_pre_init`, `filler_post_dir`), train quantiles & saturation fraction; add inference-time decay-clamp evaluation (`native` vs `gamma=1` vs `gamma=sigma(9.5)`). |
| **§2.2 — `a4_additive`** | Highest-value optional mechanistic control (`M_t = M_{t-1} + alpha_t v_t k_t^T`) | **ADOPT** | Add `a4_additive` arm (identical binder, chunk Frobenius projection `16.0`, shared init, schedule as `a4_wy`, differing only in additive vs delta-rule write) and run in Stage C Mechanism Pack (`seeds 82–84`). |
| **§5 — 16K Copy Failure** | 20/20 copy errors begin at digit 4; 19/20 on late archive pages `>= 108` (`24.36%` vs `0.37%`) | **ADOPT** | Add teacher-forced digit 1–4 probability, digit-4 margins (vs EOS, punct, competing digits), absolute page & query distance, and position-stratified forced-gold-page accuracy diagnostics in Stage C; plus optional separately labeled 4K+16K length-calibrated reader sensitivity. |
| **§6.1–6.4 Protocol** | Prospectively amended Stage C (`82–84` dev) → Stage D (`91–95` sealed `test`) contract | **ADOPT** | Implement `kvbind_router.py`, `kvbind_runner.py`, `kvbind_eval_gates.py`, and `test_kvbind.py` enforcing all 10 mandatory pre-Stage-C checks, fresh phase-specific RNG namespaces, separate `train` / `eval` entry points, and exact Gate D1/D2/D3 math. |

## 3. Immediate Execution Sequence

1. **Build Promoted Production Modules (`Scheme A`: Neon Surgical Harness → Codex `gpt-6.3-astra @ ultra` `workspace-write`)**:
   - New files ONLY (0 modifications to any existing file in `remapkv/`):
     - `remapkv/regime2/kvbind_router.py`
     - `remapkv/regime2/kvbind_runner.py`
     - `remapkv/regime2/kvbind_eval_gates.py`
     - `remapkv/tests/test_kvbind.py`
   - Run full `pytest remapkv/tests/test_kvbind.py` (including exact pilot-to-production replay, GDN `gamma=1` vs WY forward+grad equivalence, slot symmetry, A3 aligned residual zero-state & gradient checks, suffix causality, payload redaction, directive isolation, prefix KV SHA-256 immutability, frozen-file SHA-256 verification, and 1-item end-to-end tiny smoke test).
2. **Independent Pre-Stage-C Tier-L Audit (Codex `gpt-6.3-astra @ ultra` `read-only`)**:
   - Audit all new production code and tests (`P0 = 0`), then commit & push clean `HEAD`.
3. **Stage C Execution (3 Fresh Dev Seeds `82, 83, 84` + Bounded Mechanism Pack)**:
   - Run 1-item GPU canary on Ampere (`jtl110gpu`), then dispatch seeds `82, 83, 84` (7 primary arms + GDN decay-clamp + 16K reader diagnostics) in parallel across `jtl110gpu` & `jtl110gpu2`.
   - Run Stage C Mechanism Pack (`seeds 82–84`: `a4_additive`, `a4_wy` strict `exchangeable-only` with `val_crossed=0`, and multi-seed `W=1` / `lambda_qdiv=0` 4K ablations + optional length-calibrated 4K+16K reader sensitivity).
   - Run `kvbind_eval_gates.py --stage stageC` verifying ALL Stage C continuation criteria and zero document overlap with `s81` / across seeds.
4. **Stage D Locked Confirmation (`seeds 91–95`, Single-Shot Sealed `test`)**:
   - Phase D-Train (`--mode train`, ZERO `test` access): train & freeze all 35 primary checkpoints + 5 copy readers (`seeds 91–95`), archive checkpoint manifest SHAs.
   - Independent Codex `read-only` Tier-L Audit (`P0 = 0`, zero unresolved P1 affecting validity/fairness/isolation).
   - Phase D-Eval (`--mode eval --split test --unlock-sealed-test`, read-only frozen checkpoints): single-shot locked `test` evaluation (`256p/128q` @ 4K, `128p/64q` @ 16K-ZS), run `kvbind_eval_gates.py --stage stageD`, commit & push ledgers, final Turn-14 sign-off, and transition directly into **`paper-writing-relay`**.
