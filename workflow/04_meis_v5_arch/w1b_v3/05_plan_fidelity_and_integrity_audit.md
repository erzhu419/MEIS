# MEIS v5 Week-1b-v3 — Plan Fidelity, Integrity & Failure-Disclosure Audit

- **Branch / Code HEAD**: `meis-v5-hegel-attention` @ `6e684e1f54e71bf9c742ff8a45a7cbaae7128d78` (`origin/meis-v5-hegel-attention`)
- **Authorization**: Turn-4 ruling `workflow/04_meis_v5_arch/w1b_v2/03_web_turn4_reply.md` (`APPROVE_WEEK1B_V3_TWO_READER_MICRO_REPAIR — RETAIN_C4 — FREEZE_BINDING_SUM — FREEZE_BENCHMARK_GENERATORS — HOLD_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF`)

## 1. Turn-4 Plan-vs-Reality Fidelity Matrix

| Turn-4 Requirement | Status | Concrete Evidence |
| --- | :---: | --- |
| Exhaustive `6,435`-partition supervision (`S ∈ {-1,+1}^{6435×16}`, `0.393 MiB` FP32) + random balanced training layout | **EXACT** | `meis_v5/arms.py:219–234, 408–464, 742–759`; `test_week1b_v3.py` verifies exact FP32 equivalence (`atol=1e-5`), analytical `E[m]`/`SD(m)`, and target/payload-independent `torch.randperm`. |
| Generic intra-header pairwise equality relation (`rel_attn`, zero hardcoded pos `7/10`, shared across both readers) | **EXACT** | `arms.py:241–304, 362–366`; factored vs explicit 5D equivalence verified (`atol=1e-6`), `R[1,2]==0` on dup `C`. |
| Role-specific `scope`/`entity` matching (`lambda_r` init `4`, `[0,8]`, `CONFIRM`-aware, zero host scope masks on learned tier) | **EXACT** | `arms.py:260–269, 346–350, 371–401, 612–614`; exact `0.0` match penalty preserving `NULL` margin. |
| Freeze `_binding_vectors`, `benchmarks/*`, data mix, loss weights, `k=1` teacher route, learned-`NULL` policy | **EXACT** | Verbatim diff check on `_binding_vectors` = empty; `train_week1b_v3.py` imports `build_update_samples`, `PILOT`, `_update` directly from `train_week1b.py`. |
| Two readers (`c4_rtr`, `direct_ptr`, `512u`, `96u` canary first, reuse archived `full_causal@1024`), cap `<= 3,600 GPU-s` | **EXACT** | Repricing `2,808.90 s <= 3,600 s`; actual 5-task strict `scheduleurm` wall clock **`2,201.95 GPU-s (0.6117 GPU-h)`** (`1,398.05 s` headroom). |
| M7 physical-matched `random_balanced_pages` + non-M7 `rank_stratified_pages` (`4-low/4-high`) | **EXACT** | Asserted `p0 == p1` across all 128 M7 families (`within=56, cross=72`); `rank_stratified_pages` strictly scoped to non-M7 panels (Tier-L Pass 2 PASS). |
| 4-premise aliasing anti-shortcut, dup-ID swap, fixed-record scope switch, FP32 row-level replay, `sole_host_authorized` | **EXACT** | All executed in `t246390` (`04_w1b_v3_forensics.json`). |

## 2. Independent Audit, Test & Runtime Receipts

- **Tier-L Pass 1 (`read-only` Codex `gpt-6.3-astra @ ultra`, `2m 16s`)**: `reports/tierL_w1b_v3_pass1.md` -> `P0_FOUND` (`rank_stratified_pages` M7 scope/test comment + `exhaustive_dir_acc` committed `conditional` + interrupted eval retry on resume).
- **Tier-L Pass 2 (`DIFF-ONLY`, `47s`)**: `reports/tierL_w1b_v3_pass2.md` -> **`VERDICT: PASS_P0_ZERO`** (3/3 items **PASS**).
- **Pytest (`jtl311linux`, `-W error -p no:anyio tests/v5/`)**: pre-fix `t246378` `113 passed in 55.21s`; post-fix `t246379` **`113 passed in 54.70s`**.
- **Causality / Replay / Telemetry**: `G0 PASS` (`c4_rtr rej_diff = 0.0`), `G1 PASS` (`max_abs_diff = 0.0`), `FP32` aliasing replay `0/256` single-vs-batched mismatches on both readers, peak VRAM `5,577 MiB (5.45 GiB < 10.8 GiB)`, `100%` valid `GPU-` UUIDs (`58–68°C`).
- **Zero-Diff Frozen Boundaries**: `remapkv/`, `hegelkv/`, `paper*/`, `phase*/`, Week-1a/1b/1b-v2 archives, `meis_v5/benchmarks/*`, prior trainers, `_binding_vectors`, and `meis_v5/*.py` (during Turn-5 forensic/doc step) = **0 diff**.

## 3. Honest Disclosures (All Unmet Criteria & Interpretive Caveats)

1. **`V2-A` & `V3-A` FAIL on `f1_std d1/d2` ONLY (exact Turn-4 Decision Table Row 1 trigger!)**:
   - Singleton key discrimination is **already near-perfect** (`sing_top1 = 0.953 [d1] / 0.961 [d2]`, `1.000 [iso]`, `1.000 [M4]`), and `gold_page` EM is **`1.000 [d1] / 0.969 [d2]`** (rand: `1.000 / 0.961`).
   - Yet single-vector normalized additive pooling drops page accuracy under 8-vs-8 distractor variance (`exh_6435 = 0.784 [d1] / 0.770 [d2]`, `mrg = +1.104 / +1.252`, `sorted bkt = 0.719 / 0.727`, `rand bkt = 0.813 / 0.820`, `strat bkt = 0.828 / 0.820`). Note: `sorted` is actually *harder* than `random_balanced` (`0.672` vs `0.805`!) — proving the integer-order shortcut is **100% eliminated**!
2. **Zero-shot 4-premise aliasing transfer = `0.000` (exact Turn-4 Decision Table Row 3 trigger!)**:
   - On `(A∧D)∨(B∧E)` vs `(A∧B)∨(D∧E)` (every group ID appears twice in both), both `c4_rtr` (`vC = 9e-6 vs 9e-6`) and `direct_ptr` (`vC = 5.5e-5 vs 5.6e-5`) predict `NULL` on 100% of examples (`c1 = 0.000, c2 = 1.000, pair = 0.000`). Because 2-premise training always sees `2` edges (`C = A∨B` vs `A∧B`), the learned validity head treats the unseen 4-edge header as unsupported rather than generalizing to arbitrary clause-level AND-of-OR evaluation. (Does **not** cheat the primary benchmark; confirms explicit clause-level relational aggregation is required before Regime M.)
3. **`no_quarantine = 0.992 (c4_rtr) / 1.000 (direct_ptr)`**: Under `rel_attn` + `role_specific_matching`, the learned validity head (`valid_loss = 0.0002 / 0.0000`) independently achieves near-perfect revision even when the hard quarantine mask is lifted, while `lww = 0.000` and `shuffle_proofs = 0.000`. Note: hard quarantine remains structurally indispensable for OOD/unseen graph topologies and certified zero stale-exposure guarantees (`0/0/0`).
4. **Multi-value OOD ablations**: `force_k16 = 0.000` and `payload_budget_2 = 0.195 / 0.141` remain disclosed OOD negative controls under `k=1` teacher routing.

## 4. Operational Status

- `HOLD_12_SLOT_RERUN` · `REGIME_M_HOLD` · `PAPER_OFF`.
