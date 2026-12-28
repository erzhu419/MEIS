# Neon Triage — Turn-11 Senior Area Chair Ruling (`26_web_turn11_diagnosis.md`)

- **Date / Audited Commit**: `fc57b7c` (`origin/meis-v2-concentric-kv`)
- **Web Reviewer Telemetry**: `meis-v2-review-gpt` (`6.3 Astra Pro` max, `393.1s`, `38,670` chars, `model_downgrade_suspected=false`)
- **Verdict**: **`CONDITIONAL GO` — Reopen Regime 2 exclusively for the dedicated `NoPEPageRouter` interface** (upholding Turn-10 stop-loss on pre-RoPE `top_k=4` adapters; keeping `remapkv/core.py`, `remapkv/phase2_benchmark.py`, and existing `remapkv/regime2/*.py` frozen).

## Accepted P0 Repairs & Protocol Upgrades (All Verified Locally)
1. **`P0-01` (Exact Token-Decay GDN)**: Verified in `probe4_nope_router_qwen.py:169-181` that chunk pre-decay omitted intra-chunk decay of earlier writes. Adopt exact identity $D=\prod_{j=1}^C d_j$, $s_i=\prod_{j=i+1}^C d_j$, running `core.mode_w_chunk_wy(D M_0, G_0, K_c, V_c \cdot s, \alpha_c)` with FP64 forward/backward unit tests against a sequential GDN reference (`< 1e-12` fwd, `< 1e-10` bwd).
2. **`P0-02` (Corrected `donor_redirect` Metric)**: Verified in `probe4b_nope_router_fair.py:197-225` that omitting `p_swp != p_nat` duplicated `(ctrl+rev)/2`. Adopt strict flip-requiring redirect, exact directional exchange assertion, and per-example prediction/page archiving.
3. **`P0-03` (Target–Preservation Trade-Off & Joint Endpoint)**: Adopt joint 4-answer accuracy $J_i = T_i^{(0)} T_i^{(1)} U_i^{(0)} U_i^{(1)}$, 4-cut state diagnostics ($M_I, M_B, M_D, M_F$) with unrelated margin $m_U(M)$, **R1** exchangeable initial bindings (8+ split-disjoint paraphrase families, randomized updated project), and **R2** crossed-update 3-entity 2×2 challenge + query-blind constant-query control.
4. **Hygiene & Fairness Locks**:
   - Report conditional fresh-payload retention $R_{\text{retain}}$ for BOTH fixed-page and rerouted rebinding.
   - Add normalized-read ablation ($\bar r = r / \max(\|r\|, \epsilon)$) and log read norms across arms.
   - Copy shared parameters from one master initialization (`init_sha256` verified) so GDN's extra decay head does not perturb shared RNG.
   - Fix single-application `lambda_sparse` per world, sampling without replacement per epoch, 100-step moving-average train CE, periodic dev validation every 250 steps, runtime prefix KV SHA-256 fingerprints before/after eval, and exported/hashed split-disjoint token-ID manifests.
   - Test Turn-11 §5.2's neutral single-page prompt instruction (`--check-prompt-oracle`) with full error histogram before deciding between prompt-only reader vs shared stateless `Copy Q-LoRA`.
   - Include `a3_residual` (residual-conditioned router) and `slot_memory` (simple associative baseline) alongside `c0_static`, `query_blind`, `a2_gdn`, `a4_wy`, and `a4_innov` for Stage C.
   - Preserve quality/mechanism framing only (zero efficiency claims; clarify "NoPE" = no additional positional rotation in router score).

## Execution Sequence
1. **Stage A (NOW)**: Neon Harness → Codex `gpt-6.3-astra @ ultra` (`workspace-write`) implements isolated `remapkv/regime2/nope_router.py`, `remapkv/regime2/nope_router_runner.py`, and `remapkv/tests/test_nope_router.py` -> full pytest + independent `read-only` Codex Tier-L audit (`P0 = 0`).
2. **Stage B Canary (NEXT, after Stage A `P0 = 0`)**: Run `--check-prompt-oracle` (2 min) + fresh seed-81 4K exchangeable + crossed-update preservation canary (`a4_innov`, `a4_wy`, `a2_gdn`, `query_blind`, `c0_static`; 128 fresh `dev` pairs, 4 state cuts $M_I, M_B, M_D, M_F$).
3. **Stage C (3-Seed Dev `81–83`)** → **Turn-12 SAC Sign-Off** → **Stage D (5-Seed Sealed Confirmation `91–95`, 256 pairs/length @ 4K & 16K ZS)** → **Optional Compact LongMemEval Reality Check**.
