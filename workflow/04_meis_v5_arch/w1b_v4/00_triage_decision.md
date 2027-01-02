# MEIS v5 Week-1b-v4 — Turn-5 Triage Decision & Locked Contract

- **Date**: 2027-01-02
- **Reference Commit**: `11113d23bbcbcc8572fd4183fab75a3573dbccf3` (`origin/meis-v5-hegel-attention`, code HEAD `6e684e1`)
- **Turn-5 Review Source**: `workflow/04_meis_v5_arch/w1b_v3/03_web_turn5_reply.md` (`meis-v5-hegel-attn-gpt`, `6.3 Astra Pro` max)
- **Formal Ruling**: **`APPROVE_WEEK1B_V4_C4_ONLY_K4_PILOT <= 0.5 GPU-h — LOCK_WEEK1C_10_ARM_3_SEED_DESIGN — HOLD_EXECUTION_PENDING_V4 — HOLD_LEGACY_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF`**

## 1. Diagnosis Leading to Week-1b-v4

Week-1b-v3 (`c4_rtr@512`) achieved `P1–P7` 7/7 pass, `V2-B/C/D/E` and `V3-B/C` pass, `F1 iso = 1.000` vs `nb_iso = 0.117`, `F2_e2e = 0.992/1.000/0.977`, `F3 typed = 1.000 (0/2,688)`, and `F3 learned = 0.992 (2,687/2,688)`. The single remaining gap blocking `V2-A` and `V3-A` on `f1_std_d1` and `f1_std_d2` is directory compression loss:

- Pass-1 binding: `100.0%` / `100.0%`
- Singleton top-1 discrimination: `95.3%` / `96.1%`
- Gold-page EM: `100.0%` / `96.9%`
- Exhaustive 6,435-partition page accuracy (`K=1`): `78.4%` / `77.0%` (`sorted = 0.719 / 0.727`, `rand = 0.813 / 0.820`)

Approximately 17–19 pp of address discrimination is lost when 8 individual address vectors are summed into a single page vector (`K=1`). Therefore Week-1b-v4 upgrades ONLY the page directory representation to `K=4` balanced sub-page prototypes on **`c4_rtr` ONLY**, keeping binding networks, `rel_attn`, `role_specific_matching`, fine reader, backbone, data mixture, loss weights, and training horizon unchanged.

## 2. Locked `K=4` Balanced Sub-Page Prototype Specification

- **Public, stable record-ID priorities** (independent of payload, destination key, query, winning record, labels, and display `physical_pos`):
  - Page assignment (`page_layout="random_balanced"`): `blake2b(f"meis_v5_page:{family_id}:{record_id}", digest_size=8)` tie-broken by `record_id`.
  - Within-page prototype ordering & canonical exhaustive ordering: `blake2b(f"meis_v5_proto:{family_id}:{record_id}", digest_size=8)` tie-broken by `record_id`.
- **Prototype construction (FP32)**:
  - Each page of 8 public addresses is sorted by the stable prototype priority and split into `K=4` consecutive pairs (`2` keys per prototype; general balanced `divmod(m, K)` for partial pages, normalized by actual occupancy `sqrt(|P_{pk}|)`, empty prototypes masked `-inf`).
  - $s_{pk} = \frac{1}{\sqrt{|P_{pk}|}} \sum_{i \in P_{pk}} e_i$, where $e_i = \operatorname{normalize}(W_k \phi(a_i))$ and $u = \operatorname{normalize}(W_q q_c)$.
- **Log-mean-exp page aggregation (FP32)**:
  - $\ell_p = \operatorname{logsumexp}_{k \in \text{valid}(p)}(\tau u^\top s_{pk}) - \log(|\text{valid}(p)|)$, with $\tau_{\text{init}} = 16.0$ clamped to $[1.0, 64.0]$.
  - Ideal orthogonal margin at $\tau=16$: `5.657 (K=1) -> 9.927 (K=4)` at `1,024 B/page` BF16 (`2x` compression vs `K=8` singleton storage).
- **Exact indexed `6,435`-partition supervision (`I in N^{6435 x 2 x 4 x 2}`)**:
  - Canonicalize the `2*B` live records by the stable prototype priority (`B=8, K=4 -> [6435, 2, 4, 2]`; tiny `B=4, K=4 -> [35, 2, 4, 1]`).
  - Cache `I` non-persistently (never in `state_dict()`).
  - Gather scalar dot products `z = E.float() @ u.float()`, NEVER materialize a `6435 x 16 x 128` tensor.
  - `pair_scores = (tau / sqrt(G)) * z[I].sum(dim=-1)` where `G = B // K`.
  - `page_logits = logsumexp(pair_scores, dim=-1) - log(K)`.
  - `margins = S[:, t_canon] * (page_logits[:, 0] - page_logits[:, 1])`, `loss_bucket = F.softplus(-margins).mean()`.
  - Keep natural `conditional.detach()` diagnostics (`exhaustive_dir_acc`, `exhaustive_dir_mean_margin`) strictly separate from gold-binding supervision.
- **No automatic `K=8` escalation**: If `K=4` misses `>= 90%` exhaustive accuracy, inspect score distributions and the compression frontier before spending further training budget.

## 3. Turn-5 Dossier Corrections Fixed in Week-1b-v4

1. **Separate `page_layout` from `ablation` in the eval API**: Add explicit `page_layout` (`None`/`"sorted"`, `"random_balanced"`, `"rank_stratified"`) across `forward_sample`, `forward_eval_batch`, `_resolve`, and `_partition_live_terminals` (retaining legacy `ablation` aliases for backward compatibility). This ensures `page_layout="random_balanced"` + `ablation="no_binding"` runs on the exact same page assignments as natural `random_balanced`.
2. **Stable `record_id`-hashed memberships across `std`/`reord` and M7 twins**: Replace `physical_pos`-dependent shuffling in `random_balanced` with `record_id`-hashed priorities so F1 `std`/`reord` pairs and M7 counterfactual twins receive identical record-to-page and record-to-prototype memberships.
3. **Pre-training read-only rescore of archived v3 checkpoint (`00_v3_rescore_prototypes.json`)**: Rescore v3 `c4_rtr` conditional queries across `K=1, 2, 4, 8_lme, 8_max` on `128` dev families before training v4, isolating pooling gain from retraining gain. Keep `K=4` fixed as the sole trained candidate regardless of rescore outcome.
4. **4-premise compositional transfer clarification**: Four-edge proof headers already occur in training (`C = (A & B) v (D & E)` with `A, D` revoked). The zero-shot failure on `(A & D) v (B & E)` indicates learned shortcut sensitivity rather than unseen arity. Clause-level OR-of-AND aggregation is deferred to pre-Regime-M; Week-1b-v4/Week-1c add a fixed-order 4-premise diagnostic (3 partitions x 6 two-revocations x contiguous/interleaved).

## 4. Week-1b-v4 Budget, Repricing & Graduation Contract

- **Arm & Horizon**: `c4_rtr` only, `seed=501`, `updates=512`, `lr_total_updates=512`, charged canary `96`, `eval_steps=[64, 512]`, `dev_seed=202702`, `dev_families=128`.
- **Hardware**: `jtl110gpu` ONLY (`node007` excluded, `jtl110gpu2` untouched).
- **Strict Cumulative Cap**: `<= 1,800.0 GPU-s` (`0.500 GPU-h`), INCLUDING pre-training v3 rescore, `96u` canary, `96->512` resume, and post-training forensic probe.
- **Peak VRAM Ceiling**: `< 10.8 GiB` (`11,059.2 MiB`).
- **Charged-Canary Repricing Formula**:
  `S_forecast = (S_rescore + S_canary96) + 1.10 * (416 * t_75 + E_64) + 300.0 <= 1800.0`
- **Graduation Requirements**:
  - `P1–P7`: preserve all existing passes.
  - `V2-A`: sorted `d1/d2/isolated/M4` page accuracy `>= 90%` each.
  - `V2-B–E`: preserve existing thresholds.
  - `V3-A`: `K=4` exhaustive `6,435` accuracy `>= 90%` separately on all four panels (`d1, d2, isolated, M4`); random layouts pass `P3/P4/V2-A/B/C`; rank-stratified `isolated/M4 >= 90%`.
  - `V3-B/C`: preserve scope, duplicate-swap, and joint-revision requirements.
  - `Physical M7`: `>= 90%` paired responsiveness under matched `random_balanced` pages/prototypes.
  - `Integrity`: zero forbidden payload access (`G0=0.0`), passing replay (`G1`), and real-checkpoint FP32 scoring-equivalence (`< 1e-5`).

## 5. Locked Week-1c Design (`HOLD_EXECUTION_PENDING_V4`)

DO NOT execute Week-1c until Week-1b-v4 finishes and Turn 6 unlocks it.

- **Matrix**: 10 arms (`A0 full_causal`, `A1 swa_256`, `A2 local4_swa12`, `A3 c3_loglinear`, `A4 c1_sparse`, `A5 c1_diff`, `A6 direct_ptr`, `A7 c2_fixed`, `A8 c4_rtr_K1`, `A9 c4_rtr_K4`) x 3 fresh seeds (`[511, 512, 513]`) = 30 runs.
- **Confirmation Split**: `eval`, `benchmark_seed=202705`, `512` families/benchmark, checkpoint `512`, `16` fresh text batches/corpus at `4096`, long probes `[16384, 32768]`.
- **Budget**: target `10 GPU-h`, hard cap `16 GPU-h`, peak VRAM `< 10.8 GiB`, `node007` excluded.
- **Three Mandatory Fairness Fixes Before Week-1c**:
  1. Share `rel_attn` and `role_specific_matching` across `A4–A9`.
  2. Fix `c1_sparse` and `c1_diff` F2 training to use the full native competing set from update 1 with aligned differentiable log-priors; mark uncontrolled C1 and non-reader controlled F2 panels `N/A`.
  3. Track analytical isolated-access ceilings separately: `direct_ptr <= 12.1094%` vs `c2_fixed <= 53.125%`.
- **Deferred Pre-Regime-M Milestone**: Generic learned OR-of-AND clause support aggregator for compositional F3 transfer.
