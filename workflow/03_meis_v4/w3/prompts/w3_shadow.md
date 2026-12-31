# MEIS v4 Wave 3 · Worker `w3_shadow` (Track 8A · Standalone Shadow Portal)

Please work and respond strictly in **English**.

## Mission
Implement Wave 3 Track 8A (Standalone Training-Time Shadow Portal Regularizer on R4, with optional R3 transfer support), per `workflow/03_meis_v4/attachments/MEIS_v4_wave3_dispatch.md` (§T8 and §8A).

Inspect (read-only!) `hegelkv/v4/track3b_moe_curvature.py`, `hegelkv/v4/run_track3b.py`, `hegelkv/executor.py` (especially lines 1510–1570 for the portal update point), and `hegelkv/v4/w3/contracts.py`.

## Exclusive File Ownership (DO NOT edit any other files!)
Create ONLY:
1. `hegelkv/v4/w3/shadow_portal.py`
2. `hegelkv/v4/w3/run_t8a_shadow.py`
3. `hegelkv/tests/test_w3_shadow_portal.py`
4. `workflow/03_meis_v4/w3/report_shadow_portal.md`

## Hard Boundaries
- ZERO edits to `remapkv/`, `paper*/`, `phase*/`, `hegelkv/{interface.py,__init__.py,modules/,quotient/,sota_bench/,executor.py,train_eval.py,r6_qwen_adapter.py}`, existing `hegelkv/v4/*.py`, or `hegelkv/v4/w3/{__init__.py,contracts.py}`.
- Verify `git diff --name-only 744ff24 -- remapkv paper* phase* hegelkv/interface.py hegelkv/__init__.py hegelkv/modules hegelkv/quotient hegelkv/sota_bench hegelkv/executor.py hegelkv/train_eval.py hegelkv/r6_qwen_adapter.py` is empty before committing.
- Never monkey-patch frozen globals.

## Exact Requirements

### 1. `hegelkv/v4/w3/shadow_portal.py`
- Implement the exact counterfactual shadow-portal surrogate gradient operator:
  - `u(S) = Σ_{i∈S} softmax(scores_S)_i * stopgrad(features_S_i)`
  - `d = u(V ∪ E) - u(V)`
  - `h_new = h_vertical + λ * (d - stopgrad(d))` (default `λ = 1.0`, skip rows without legal shadow edges, zero hard shadow hops in forward pass!).
  - Public, causal shadow edge slate `E` constructed ONLY from legal visible destinations at the same visited vertical parents during training (ZERO reading of donor private bytes!).
  - Null-detach control (`shadow_mode="null"`): detach entire increment and assert vertical gradient parity!
  - Sham control (`shadow_mode="sham"`): permute legal destinations within the same visible archive and depth bucket preserving toll, eligibility, and edge counts; log unmatched/degenerate permutation fraction.
- Implement LIVE chart probability balancing loss:
  - `L_balance = 0.01 * KL(mean_live_chart_probs || U_4)` computed directly from **live differentiable** chart probabilities (NOT detached `last_chart_weights`!).
  - Log per-query chart entropy and `max_chart_mass` separately.
- Implement all **8 R4 arms**:
  1. `mixed_V` (mixed curvature, vertical only)
  2. `mixed_S` (mixed curvature, real shadow portal)
  3. `mixed_Z` (mixed curvature, permuted sham shadow)
  4. `mixed_B` (mixed curvature, live chart balancing only)
  5. `mixed_SB` (mixed curvature, real shadow + live chart balancing)
  6. `mixed_H` (mixed curvature, original physical portal bridge replicating Wave 1 `t3b_mixed_curv_portal`)
  7. `fixed_V` (4 identical fixed-curvature charts at `c=1`, vertical only, all 4 routing heads retained)
  8. `fixed_S` (4 identical fixed-curvature charts at `c=1`, real shadow portal)
- Implement `export_stripped_vertical(model)` returning an inference-only copy/state removing ALL shadow-edge buffers/storage, keeping exact vertical inference width and identical forward logits.

### 2. `hegelkv/v4/w3/run_t8a_shadow.py`
- Clean CLI: `--arm`, `--regime {r4,r3}`, `--train-len 4096`, `--eval-lens 4096 16384`, `--steps 800`, `--batch-pairs 4`, `--eval-pairs 128`, `--train-seed 401`, `--eval-seed 401`, `--lr 0.002`, `--grad-clip 1.0`, `--amp fp16`, `--device`, `--shadow-lambda 1.0`, `--balance-coeff 0.01`, `--output-json`.
- **Decoupled `--train-seed` and `--eval-seed`!** Fix backbone tensors, minibatch order, and RNG independently of optional shadow/balance modules so `V/S/Z/B/SB` are strictly paired!
- Log actual hard shadow hops (must be **0** for all shadow arms during both training AND eval!), shadow proposal counts, active shadow row fraction, live `kl_balance_loss`, `chart_entropy`, `max_chart_mass`, `sham_degenerate_frac`, `accuracy`, `private_accuracy`, `public_accuracy`, `pg_hit_rate`, `peak_vram_bytes`, `train_sec`, `eval_sec`.
- Validate output with `assert_finite_json`.

### 3. Tests (`hegelkv/tests/test_w3_shadow_portal.py`)
Must pass 100% on CPU:
- **Fixed-weight vertical forward logit parity == 0.0** across `V`, `S`, `Z`, `B`, `SB`, `fixed_V` vs `fixed_S`!
- **Zero hard shadow hops** during both training and eval for all shadow arms (`S`, `Z`, `SB`, `fixed_S`).
- **Nonzero gradient difference** between `S` and `V` on active fixtures (confirming surrogate gradient flows into vertical scorer!).
- **Null-detach parity**: `shadow_mode="null"` produces identical gradients to `V`.
- **Live balance gradient**: `L_balance` has nonzero gradient w.r.t. chart routing logits (proving it's NOT detached!).
- **Stripped export**: `export_stripped_vertical` removes edge storage and preserves exact forward logits.
- **No private-byte access**: mutating donor private bytes leaves shadow edge slate and gradients unchanged.
- Tiny 2-step CPU CLI smoke for `mixed_S`, `mixed_Z`, `mixed_B`, `fixed_S` producing valid finite JSON with decoupled `--train-seed` / `--eval-seed`.

## Completion
1. Run `python3 -m pytest -q hegelkv/tests/test_w3_shadow_portal.py` and confirm 100% PASS.
2. Verify protected paths `0 diff vs 744ff24`.
3. Write concise English summary to `workflow/03_meis_v4/w3/report_shadow_portal.md`.
4. Commit all owned files on your branch `w3/shadow-portal` (do NOT merge or push).
