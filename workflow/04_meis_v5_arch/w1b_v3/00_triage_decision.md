# MEIS v5 Week-1b-v3 — Turn-4 Triage Decision & Execution Contract

- **Source Review**: `workflow/04_meis_v5_arch/w1b_v2/03_web_turn4_reply.md` (`meis-v5-hegel-attn-gpt`, `6.3 Astra Pro` max, `0` downgrade, `279.3s`, verified on `c1c4ec754a74a37d3f1c368665dcc5ee6d43eaef`)
- **Verdict**: **`APPROVE_WEEK1B_V3_TWO_READER_MICRO_REPAIR — RETAIN_C4 — FREEZE_BINDING_SUM — FREEZE_BENCHMARK_GENERATORS — HOLD_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF`**
- **Budget Cap**: **`<= 3,600.0 GPU-s (1.0000 GPU-h)`** cumulative across both readers (`c4_rtr`, `direct_ptr`), charged `96u` canaries, resumed `512u` runs, dev evals, and all Turn-4 forensic diagnostics on `jtl110gpu` (`node007` excluded, `jtl110gpu2` untouched).
- **Dense Reference**: Reuses archived Week-1b-v2 `full_causal@1024` (`P1=PASS, M1=1.000, M4=M6=M7=0.000, F1_iso=0.047, FW_ppl=697.5`; `P1@512=FAIL` retained).
- **Zero-Diff Frozen Boundaries**: `_binding_vectors` in `arms.py`, `meis_v5/benchmarks/*`, `train_week1b.py`, `train_week1b_v2.py`, `train_regime_s.py`, `backbone.py`, `contracts.py`, frozen MEIS v1–v4, Week-1a/1b/1b-v2 archives, and `Assumption-Agent`.

## 1. Accepted Turn-4 Architectural Upgrades (3 Targeted Repairs)

1. **Partition-Invariant Directory Learning (`arms.py`, `c4_rtr` only — retains normalized additive directory)**:
   - **Random balanced physical pages during training** (`page_directory_train_layout="random_balanced"`): target- and payload-independent shuffle via `torch.randperm`.
   - **Exhaustive balanced-partition supervision** (`page_directory_supervision="exhaustive_balanced"`): precompute fixed sign matrix $S \in \{-1, +1\}^{6435 \times 16}$ (`0.393 MiB` FP32, $S[:, 0]=+1$, row sum $0$; `35 x 8` for tiny `B=4`). For target index $t$, normalized public address keys $E$, normalized conditional query $u$, and learned $\tau \in [1, 64]$:
     $$z = E u, \qquad \Delta = \frac{\tau}{\sqrt{B}}(S z), \qquad m_r = \Delta_r S_{r,t}, \qquad L_{\mathrm{bucket}} = \frac{1}{|\mathcal{P}|}\sum_r \operatorname{softplus}(-m_r).$$
   - Natural inference opens strictly **1 page** (`t_limit = 8`) with zero extra header/payload inspections.
2. **Generic Intra-Header Pairwise Equality Relation (`header_encoder_mode="rel_attn"`, shared by `c4_rtr` and `direct_ptr`)**:
   - Compute $R_{ij} = \mathbf{1}[i \ne j]\mathbf{1}[t_i = t_j]\mathbf{1}[r_i = r_j]$ from public header tokens and public field roles $r_i$ (zero labels, zero hardcoded positions `7/10`, padding excluded).
   - 1-layer Pre-LN relational Transformer (`d=128, 4H, FFN=256, SiLU, dropout=0`) with learned $\beta_h$, $v_{\mathrm{eq}}^h$, and residual $w_{\mathrm{eq}} \max_j R_{ij}$ (factored exact output, mathematically identical to $\sum_j A_{ij}(V_j + R_{ij} v_{\mathrm{eq}})$).
3. **Role-Specific Query/Header Matching (`role_specific_matching=True`, shared by `c4_rtr` and `direct_ptr`)**:
   - Separate normalized projections for `scope` and `entity` (`lambda_r` init `4.0`, clamped `[0.0, 8.0]`), subtracting $\lambda_r (1 - \hat{q}_r^\top \hat{k}_{ir})$ in FP32 before `NULL` logit when both public fields exist.
   - Strips leading `QUERY_SEP_ID (4)` and optional `CONFIRM (15)` from query tokens. Zero host scope masks on learned tier; matching candidates incur exact `0.0` penalty relative to `NULL`.

## 2. Repricing, Kill Switches & Graduation Gates

- **Charged `96u` Canary Repricing Formula (strict `scheduleurm` wall clock, GPU-seconds)**:
  $$S_{\mathrm{forecast}} = S_{\mathrm{sched}} + 1.10 \sum_{i=1}^{2}(416\,t_{75,i} + E_{64,i}) + 600 \le 3600.$$
- **Kill Switches**: `S_forecast > 3,600 s`, peak VRAM `>= 10.8 GiB`, `G0/G1` failure, unauthorized payload inspection, nonfinite gradients, exhaustive-vs-explicit FP32 mismatch, or target/payload-dependent partition shuffle.
- **Gates**:
  - Original `P1–P7` (with archived `full_causal@1024` for `P1`) + `V2-A..V2-E` (`batched step_512.json` as official primary gate source!).
  - **`V3-A` (Partition robustness)**: `P3/P4/V2-A/B/C` repeated on fresh balanced random layouts; `>= 90%` exhaustive `6,435`-partition mean directory accuracy on `d1, d2, isolated, M4`; `>= 90%` page accuracy on rank-stratified (`4-low/4-high`) `isolated` and `M4`.
  - **`V3-B` (Scope resolution)**: both readers `>= 80%` paired learned `conflicting_scopes` accuracy (plus duplicate-ID swap and fixed-record scope-switch diagnostics).
  - **`V3-C` (Joint revision)**: both readers `>= 50%` learned 21-event joint accuracy, with `<= 14` errors across the other 17 events aggregated over 128 families.
  - **Separate transfer diagnostic**: 4-premise aliasing `(A∧D)∨(B∧E)` vs `(A∧B)∨(D∧E)` (reported separately; required before Regime M).

## 3. Tier-L Audits & Verification Receipts

- **Tier-L Pass 1 (`read-only` Codex `gpt-6.3-astra @ ultra`, `2m 16s`)**: `workflow/04_meis_v5_arch/w1b_v3/reports/tierL_w1b_v3_pass1.md` -> `P0_FOUND` (1 P0 on `rank_stratified_pages` M7 scope/test comment, 2 P1s: `exhaustive_dir_acc` committed `conditional` vs gold `address`, and interrupted scheduled eval retry on resume).
- **Minimal Surgical Fixes**: Scoped `rank_stratified_pages` strictly to non-M7 (`f1_isolated`, `f2_M4`, `f1_std`) while `random_balanced_pages` (`physical_pos` seeded shuffle) serves as the verified physical-matched M7 twin layout (`raw_pages[0] == raw_pages[1]`); computed `exhaustive_dir_acc`/`exhaustive_dir_mean_margin` from committed `conditional`; added `meta["step"] in args.eval_steps and meta.get("last_dev_step") != meta["step"]` retry.
- **Tier-L Pass 2 (`DIFF-ONLY`, `47s`)**: `workflow/04_meis_v5_arch/w1b_v3/reports/tierL_w1b_v3_pass2.md` -> **`VERDICT: PASS_P0_ZERO`** (3/3 items **PASS**).
- **Pytest (`jtl311linux`, `-W error -p no:anyio tests/v5/`)**: pre-fix `t246378` `113 passed in 55.21s`; post-fix `t246379` **`113 passed in 54.70s`** (`97` legacy + `16` new `test_week1b_v3.py`).
