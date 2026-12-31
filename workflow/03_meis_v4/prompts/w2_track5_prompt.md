# Neon Surgical Harness Prompt — MEIS v4 Wave 2 Track 5: Multi-Head Rank-r Dynamic Metric Tensor

Respond strictly in **English**.

## Mission
Implement **Track 5** in `hegelkv/v4/`: break the v2.1 rank-1 single-head simultaneous-swap ceiling on `remapkv.benchmark` **Condition 10b (`global_rule_incompatible_perm`)** using a **Multi-Head Rank-$r$ Bilinear Dynamic Metric Tensor** $G_t(q) = I + \sum_{h=1}^H \gamma_h P_Q^{(h)} M_t^{(h)} W_Q^{(h)}$ acting on **BOTH `q_raw` and `q_hat`**, with zero label leakage and zero edits to `remapkv/`.

## Strict File Whitelist (ZERO Edits Outside This List!)
You may ONLY create/edit:
- `hegelkv/v4/track5_multihead_metric.py`
- `hegelkv/v4/run_track5.py`
- `hegelkv/tests/test_v4_track5.py`
- `workflow/03_meis_v4/reports/track5_build_report.md`

**FORBIDDEN**: Do NOT modify `remapkv/`, `paper*/`, `phase*/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/quotient/`, `hegelkv/sota_bench/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, `hegelkv/r6_qwen_adapter.py`, or any Track 1/2/3/4/6 file under `hegelkv/v4/`.

## Technical Specification
Inspect `remapkv/core.py`, `remapkv/benchmark.py` (especially `global_rule_compatible`, `global_rule_incompatible_perm`, `global_rule_plus_local_churn`, `AddressInputs`, `Archive`, `PairBatch`), and `remapkv/phase1_experiment.py` carefully before coding.

**Key Mathematical Context (`remapkv/benchmark.py` Cond 10b)**:
- Pages for entity 0 sit at `(loc_0 + rule_0)/sqrt(2)` and `(loc_0 + rule_1)/sqrt(2)`.
- Probe 0 starts at `loc_0` (must swap `rule_0 -> rule_1`: shift `+(rule_1 - rule_0)`).
- Probe 1 starts at `loc_0 + rule_1 - rule_0` (must swap `rule_1 -> rule_0`: shift `-(rule_1 - rule_0)`).
- A single rank-1 update $\Delta M = \alpha (v - Mk) k^\top$ driven by one rule-alias write `(rule_alias, rule_0 -> rule_1)` can shift uniformly along `rule_1 - rule_0`, so it **cannot** simultaneously map `Probe 0 -> Page 1` and `Probe 1 -> Page 0` (exact rank-1 / translation ceiling!).
- A **Multi-Head Bilinear Dynamic Metric Tensor** acting on **both** the state-space probe `q_hat` and raw semantic query `q_raw`:
  $$\tilde{q} = q_{\text{raw}} + \sum_{h=1}^H \gamma_h P_Q^{(h)} \bigl(M_t^{(h)} (W_Q^{(h)} q_{\text{raw}})\bigr) + \sum_{h=1}^H \beta_h P_Q^{(h)} \bigl(M_t^{(h)} \hat{q}^{(h)}\bigr)$$
  (where each head $h$ owns subspace projections $W_K^{(h)}, W_V^{(h)}, W_Q^{(h)}, P_Q^{(h)} \in \mathbb{R}^{d_h \times d}$, per-head state $M_t^{(h)} \in \mathbb{R}^{d_h \times d_h}$, and per-head Gram $G_t^{(h)} \in \mathbb{R}^{d_h \times d_h}$ — full Cholesky via `remapkv.core.gram_support_cholesky` or diagonal via `remapkv.core.diagonal_support`!)
  **CAN** implement a rank-$r$ ($r \ge 2$) signed/Givens-like involution: head A writes rule-flip displacement conditioned on `rule_0` alignment in `q_raw`, while head B writes the opposite sign conditioned on `rule_1` alignment in `q_raw` — flipping BOTH probes simultaneously from ONE causal rule write without ever seeing labels or future queries!
  (Double-check whether `raw_q` in `PairBatch.inputs` contains `ROUTE_SCALE * locators` and how `objects` encodes `rules` — strictly use ONLY `batch.inputs` and `batch.archive.addresses` at inference, NEVER `batch.gold_pages`, `batch.archive.payloads`, or `batch.event_labels`!)

1. **`hegelkv/v4/track5_multihead_metric.py`**:
   - Reuse `remapkv.core` primitives (`signed_norm`, `gram_support_cholesky`, `diagonal_support`, `deadzone_gate`, `frobenius_project`, `guarded_directional_innovation`).
   - Implement `MultiHeadMetricReMapKV(nn.Module)` with **5 exact arms**:
     - `t5_rank1_single_head`: single-head $H=1$ baseline (`d_h = d`, standard rank-1 ReMapKV-style state + additive `q_hat` action).
     - `t5_multihead_add_h4`: matched-capacity control with $H=4$ heads (`d_h = d`, or matched subspace dims — document exact param counts!) using ONLY `q_hat` (NO bilinear `q_raw` action — isolates whether multi-head capacity alone or the bilinear `q_raw` metric action breaks Cond 10b!).
     - `t5_metric_tensor_h4`: $H=4$ heads, bilinear `q_raw` + `q_hat` metric tensor action, **full Cholesky** Gram support.
     - `t5_metric_tensor_h8`: $H=8$ heads, bilinear `q_raw` + `q_hat` metric tensor action, **full Cholesky** Gram support.
     - `t5_metric_tensor_h4_diag`: $H=4$ heads, bilinear `q_raw` + `q_hat` metric tensor action, **diagonal** Gram support (ablation).
   - Shared causal AdmissionHead per head (or shared weights across heads over surface cues `utterance_features` + per-head `(f_sup, s_resp, delta)` — zero access to `template`, `context`, or `event_labels` at inference!).
   - Track exact **SVD `effective_metric_rank`** (entropy effective rank $\exp(H(\sigma/\sum\sigma))$ of the learned/induced delta operator $A_{\text{eff}} = \sum_h \gamma_h P_Q^{(h)} \Delta M^{(h)} W_Q^{(h)}$), `write_sparsity`, `max_state_frob_norm`, and `cond10b_both_probes_exact` (both Probe 0 AND Probe 1 land on the exact swapped target pages simultaneously!).
   - Efficiency: use chunked / fast PyTorch forward (no needlessly slow nested Python loops; support batched `CUDA` and `CPU`, FP32 inside Cholesky/state updates). Note: `batch.inputs.utterance_features` has shape `(2, B, L, D_CTX)` and only differs from control at `fork` (and `fork+1` for double-flip), so fast sequential or vectorized chunk scan runs easily in seconds per epoch on GPU!

2. **`hegelkv/v4/run_track5.py`**:
   - CLI supporting `--arm`, `--conditions` (default all 9: `global_rule_incompatible_perm`, `global_rule_compatible`, `global_rule_plus_local_churn`, `single_alias_flip`, `two_hop_chain`, `correlated_keys`, `quoted_hypothetical_rejected`, `unrelated_bindings`, `ood_aliases_templates`), `--steps`, `--batch-size`, `--eval-pairs`, `--seq-len`, `--num-pages`, `--dim`, `--seed`, `--device`, `--lr`, `--output-json`.
   - Train on mixed canonical training conditions (strictly disjoint seeds/hemispheres from eval; `ood=True` at eval for `ood_aliases_templates`!). Do NOT leak `event_labels` or `gold_pages` into model forward.
   - Report per-condition: `target_acc`, `paired_both_world_acc`, `unrelated_acc`, `cond10b_both_probes_exact` (for Cond 10b), `revision_recall`, `false_write_rate`, `effective_metric_rank`, `max_state_frob_norm`, `param_count`, `peak_vram_bytes`, `train_sec`, `eval_sec`.

3. **`hegelkv/tests/test_v4_track5.py`**:
   - Deterministic CPU tests verifying:
     1. **Exact mathematical rank-1 ceiling vs multi-head bilinear metric tensor**: constructive test showing NO single rank-1 `q_hat`-only shift `(v - Mk)k^T` can simultaneously solve both Cond 10b probes (when `loc_0` and `loc_0 + r1 - r0` receive the same constant shift, at least one probe fails), AND proving an explicit 2-head bilinear metric tensor $G_t(q_{\text{raw}})$ swaps **both** probes simultaneously with margin `> 0` and `effective_metric_rank >= 1.9`!
     2. **Zero label leakage**: mutating `gold_pages`, `archive.payloads`, and `event_labels` yields **bitwise identical** model predictions (`torch.equal`).
     3. **Deadzone & Frobenius invariants**: zero-gate step leaves `M_t^{(h)}` and `G_t^{(h)}` bitwise unchanged; Frobenius norm stays `<= max_frob_norm`.
     4. **Full vs diagonal Gram parity** on orthogonal keys and divergence on correlated keys.
     5. **SVD `effective_metric_rank`** bounds and finite gradients across ALL 5 arms.
     6. **End-to-end 2-step smoke train + eval** on `global_rule_incompatible_perm` & `single_alias_flip` for ALL 5 arms on CPU with zero NaNs.
     7. Verify zero modifications to protected paths vs `744ff24`.

## Verification & Delivery
1. Run `python3 -m pytest -q hegelkv/tests/test_v4_track5.py` (CPU; must pass 100%).
2. Run a quick 2-step smoke CLI of `run_track5.py` (`--arm t5_metric_tensor_h4 --steps 2 --eval-pairs 8 --seq-len 512 --num-pages 16 --device cpu`) and verify valid JSON with zero NaNs.
3. Write `workflow/03_meis_v4/reports/track5_build_report.md` summarizing the math proof, design, files, exact test results, and parameter counts of all 5 arms.
4. Commit your changes cleanly on branch `v4/track5-multihead-metric` (single English commit message, NO checkpoints/logs). Do NOT push or merge.
