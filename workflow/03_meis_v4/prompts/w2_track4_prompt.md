# Neon Surgical Harness Prompt — MEIS v4 Wave 2 Track 4: Exact Quotient Class Contraction & Base/Affine Fiber Bundle

Respond strictly in **English**.

## Mission
Implement **Track 4** in `hegelkv/v4/`: eliminate the vertical slot-displacement & supervision loss seen in `m4_quotient_glued` (`19.14%`) via **exact `scatter_max` quotient class contraction BEFORE top-B beam selection**, and combine it with a **Base / Affine Fiber Bundle** (`r_fiber=8`) + physical quotient portals (`ovr == 0.0`).

## Strict File Whitelist (ZERO Edits Outside This List!)
You may ONLY create/edit:
- `hegelkv/v4/track4_quotient_fiber.py`
- `hegelkv/v4/run_track4.py`
- `hegelkv/tests/test_v4_track4.py`
- `workflow/03_meis_v4/reports/track4_build_report.md`

**FORBIDDEN**: Do NOT modify `remapkv/`, `paper*/`, `phase*/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/quotient/`, `hegelkv/sota_bench/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, `hegelkv/r6_qwen_adapter.py`, or any Track 1/2/3/5/6 file under `hegelkv/v4/`.

## Technical Specification
Inspect `hegelkv/quotient/equivalence.py`, `hegelkv/quotient/m4_quotient.py`, `hegelkv/executor.py`, `hegelkv/modules/m4_vanilla.py`, `hegelkv/v4/track3b_moe_curvature.py`, and `hegelkv/bench_suite.py` before coding.

1. **`hegelkv/v4/track4_quotient_fiber.py`**:
   - **Class Contraction (`QuotientContractedDirectory`, `QuotientContractedGeometry`)**:
     - Reuse `EquivalencePartitioner` for bounded mutual equivalence classes (`<= 3` members per class; deterministic `class_id = min member id` within each `(row, level)`).
     - NO extra glued vertical slots displacing children! Preserve vanilla child slot count/order and vertical proposal structure.
     - During proposal/scoring, compute exact class-contracted score per unique `class_id` via `scatter_max` (or grouped `amax` in FP32, `autocast` disabled) across the candidate's class members **BEFORE** top-$B$ beam selection.
     - Guarantee **distinct classes in the top-$B$ beam** (deduplicate by `(row, class_id)` retaining the highest-scoring member per class before selecting top-$B$, with deterministic tie-breaking by node id).
     - Route the selected beam slot to the **exact argmax winning member's physical node id / children / leaf** (never silently drop or overwrite the winning member's payload/children). Track honest `quotient_active_rate`, `class_contraction_rate`, `duplicate_class_prevented_rate`, and `argmax_switch_rate` (how often a peer beat the anchor member).
     - Support `set_sham_quotient(True)`: exact peer permutation preserving class size distribution, `peer_weight`, and level boundaries (matching Wave 1 `t1_sham_wkeep` rigor).
     - Support `set_quotient_off(True)` disabling contraction cleanly even on an already-indexed bank.
   - **Base/Affine Fiber Bundle (`BaseFiberQuotientGeometry`)**:
     - Reuse `expmap0_smooth` / `poincare_distance_smooth` / learnable hyperbolic curvature `c >= 0` from `hegelkv/v4/track3b_moe_curvature.py` (do NOT modify Track 3B!).
     - Decompose node & query scoring into:
       - **Shared isometric base coordinate** $b_u$ (invariant across class members when contracting/sharing), and
       - **Low-rank zero-init tangent affine fiber** $f_u = A z_u + t$ (`r_fiber = 8`, gated by learned scalar/MLP fiber gate initialized so initial behavior smoothly matches the base geometry), carrying role-specific affine permutation state per node.
     - Support exact physical portal mode (`use_portal=True`) using `QuotientDirectory`-style physical `Kind.EDGE` portals while keeping `quotient_peer_valid` disabled on vertical slots (`ovr == 0.0`).
   - **5 Arms**:
     - `t4_glued_baseline` (frozen `m4_quotient` glued mode wrapper for matched comparison)
     - `t4_contract_only` (exact `scatter_max` contraction + distinct-class beam, no fiber, no portals)
     - `t4_contract_sham` (exact sham peer permutation preserving class sizes & `peer_weight`, matched to `t4_contract_only`)
     - `t4_contract_fiber` (contraction + Base/Affine Fiber Bundle, no portals)
     - `t4_contract_fiber_portal` (contraction + Base/Affine Fiber Bundle + physical portals, `ovr == 0.0`)

2. **`hegelkv/v4/run_track4.py`**:
   - CLI supporting `--arm`, `--regime {r3_compact_ood, r4}`, `--train-len`, `--eval-lens`, `--steps`, `--batch-pairs`, `--eval-pairs`, `--seed`, `--device`, `--amp {none,fp16,bf16}`, `--lr`, `--grad-clip`, `--r-fiber`, `--output-json`.
   - Reuse `hegelkv.bench_suite.sample_batch` / `hegelkv.train_eval` training conventions with zero label leakage (eval splits separate, strict no-grad eval).
   - Output clean JSON with `accuracy`, per-branch/slice metrics (`R3`: `branch_B/D/E/F`, `causal_contrast`, `copy_spurious_rate`), `quotient_active_rate`, `class_contraction_rate`, `duplicate_class_prevented_rate`, `argmax_switch_rate`, `fiber_gate_mean`, `learned_c`, `j_rt`, `hop_rate`, `ovr`, `param_count`, `peak_vram_bytes`, `train_sec`, `eval_sec`, and zero NaNs.
   - Note: check `hegelkv.executor.HegelKVExecutor` compatibility carefully so `_QuotientNodeBank`-style batch-subsetting on edits works without shape/slot bugs.

3. **`hegelkv/tests/test_v4_track4.py`**:
   - Deterministic CPU tests verifying:
     1. Exact `scatter_max` contraction equivalence vs naive brute-force per-class max (including ties & masked slots).
     2. Distinct-class beam guarantee: when two candidates share the same `class_id` and both outscore a third distinct class, top-2 beam contains the winning member of the first class AND the third distinct class (exact `duplicate_class_prevented_rate > 0`).
     3. Exact argmax winner routing routes to the winning member's physical children/leaf (verified with synthetic unequal-score peers).
     4. Sham permutation preserves class sizes, level boundaries, and `peer_weight` sums identically.
     5. Base/Affine Fiber Bundle has smooth finite gradients at `c=0` and `c>0`, and zero-init fiber matches base geometry closely at init while training moves `fiber_gate_mean` / `A` / `t`.
     6. `t4_contract_fiber_portal` enforces `ovr == 0.0` (vertical `quotient_peer_valid` all False) while allowing `hop_rate` via `Kind.EDGE`.
     7. End-to-end 2-step smoke train + eval for ALL 5 arms on `r3_compact_ood` and `r4` (`length=512` or minimum valid length).
     8. Verify `git diff --name-only 744ff24 -- <protected_paths>` is empty.

## Verification & Delivery
1. Run `python3 -m pytest -q hegelkv/tests/test_v4_track4.py` (CPU; must pass 100%).
2. Run a quick 2-step smoke CLI of `run_track4.py` (`--arm t4_contract_fiber_portal --regime r3_compact_ood --steps 2 --device cpu`) and verify valid JSON with zero NaNs.
3. Write `workflow/03_meis_v4/reports/track4_build_report.md` summarizing design, files, exact test results, and any honest caveats.
4. Commit your changes cleanly on branch `v4/track4-quotient-fiber` (single English commit message, NO checkpoints/logs). Do NOT push or merge.
