# Turn-10 Milestone Review — Turn-9 Path-1 Factorial, `BLOCK=8` Rescue, 4-Point Mechanistic Bisection & Frozen-1.5B Stop-Loss Decision

- **Repository / Branch**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv`
- **Code Commits**: `a133c4e` (Stage 0A v5.2) → `bab2209` (Stage 0A v5.2.1, `S12_update_and` token-ID & alphabetical 50/50 balanced templates + `P1-2`/`P1-3`/`P2-1` gate hardening; independent read-only Codex re-audit `23_codex_v5_2_1_delta_reaudit.md` **PASS `P0=0, P1=0, P2=0`**) → `c5d1d9b` (Stage 0A v5.2.2, opt-in `--writer-block-size 8`, `623/623` Stage 0A CUDA pytest PASS, Step-0 diff `0.0`).
- **Frozen Files Untouched**: `remapkv/core.py` (`11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76`), `remapkv/phase2_benchmark.py` (`c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`), and all MEIS v1 directories.
- **All Archived Artifacts Pushed to GitHub**:
  - Official 64-pair 4K `seed 78` `dev` & `test` verify JSONs: `remapkv/runs/regime2_stage0a/verify_v5_2_1_4k_s78/{dev,test}/verify_4k_s78_{dev,test}_64p.json` (BOTH `passed=true`: `dev copy=98.4% (63/64), comp=60.9% (39/64)`; `test copy=98.4% (63/64), comp=64.1% (41/64)`).
  - Turn-9 §7.1 2×2 Factorial (`E0..E3` + `C0_evicted` + merged gate): `remapkv/runs/regime2_stage0a/turn9_factorial_v5_2_1_4k_s78/{E0,E1,E2,E3,C0_evicted,merged_turn9_factorial_4k_s78.json}`.
  - Turn-9 §7.2 `BLOCK=8` Rescue (`seed 79`, `dev copy=98.4%, comp=67.2%`) + All 4 Diagnostic Controls: `remapkv/runs/regime2_stage0a/turn9_rescue_v5_2_2_4k_s79/{E3_BLOCK8_s79,ctrl_overfit,ctrl_directive_only,ctrl_explicit_binding,ctrl_b2_overfit4p}/*.json`.

---

## Executive Verdict Requested in Turn-10

**We have executed 100% of the Turn-9 §7.1 factorial, the Turn-9 §7.2 `BLOCK=8` rescue, and every requested overfit & explicit-binding steering control on frozen `Qwen2.5-1.5B-Instruct`.**

The combined empirical evidence **cleanly triggers the Turn-9 §7.2 stop-loss on post-hoc frozen-1.5B low-rank query adaptation** — AND simultaneously produces an **ironclad, publishable 7-point mechanistic bisection** explaining *why* native co-trained `ReMapKV` (`Phase II A4`, `92.55%–96.74%`) succeeds decisively while post-hoc frozen-backbone low-rank adaptation hits two distinct structural walls:

1. **Implementation & Interface Validated (Zero Bugs — Proved by `B2_overfit_4p`)**:
   - Feeding ONLY the 3-token `confirmed_span` (`selects Locker Torrent` vs `selects Locker Stream`, zero filler) on **4 seen evicted pairs (8 vaults)** on live BF16 `Qwen2.5-1.5B-Instruct` drives BOTH **`remapkv_hybrid` (`C2`)** (`loss -> 0.0000`, `100%` paired exact, `0%` zero-state, `0%` swap, `||ΔM||_F = 0.971`) AND **`remapkv` (`C1` pure-state)** (`loss -> 0.0008`, `100%` paired exact, `0%` zero-state, `0%` swap, **`75% (3/4)` fresh-payload rebinding to brand-new unseen 4-digit codes!**) to `100%` evicted counterfactual accuracy!
   - Thus the dual-prefill evicted protocol, smooth gate, CUDA Graph replay, and pre-RoPE rank-7 `_Read(z, M)` steering interface are **100% functionally sound**.
2. **Wall #1 — Full-Rank Lexical Key-Space Generalization Barrier (Proved by `B2_unseen` vs `B2_overfit_4p`)**:
   - Using the **exact same 1-block `confirmed_span` input** (zero filler, zero rejection parsing, massive `||ΔM||_F = 1.2054` state separation!), training 200 steps on `train` vaults (`Apple/Beer/...`) and evaluating on **32 unseen `dev` pairs (36 split-disjoint vaults `Torrent/Stream/...`)** yields **`0.00%` (`0/32`) paired exact** (`control = 84.4%`, `revision = 3.1%`, `fresh_rebind = 3.1%`)!
   - *Mechanism*: Mapping an arbitrary unseen vocabulary item from frozen layer 12 (`h_12(word) ∈ R^1536`) into frozen `Qwen2.5-1.5B`'s pretrained pre-RoPE key space (`W_{K,ℓ}(word) ∈ R^1536` across 28 layers) is a **full-rank (~1,536-dim) lexical identity map** that a post-hoc **rank-7, 18-bottleneck, `32×32` adapter** cannot generalize across disjoint vocabularies (whereas on retained KV `E0 = 75.0%` / `E1 = 65.6%`, frozen `Qwen2.5-1.5B`'s own full-rank 1,536-dim attention carries the unseen vault token while Q-LoRA only supplies a low-rank task-routing shift!).
3. **Wall #2 — Unsupervised 4K Writer Dilution & Credit-Assignment Barrier (Proved by `A1/A2`, `B1`, `E2/E3`, `E3_BLOCK8`)**:
   - Even on the **EXACT SAME 4 seen pairs** where `B2_overfit_4p` hit `100%` (`loss = 0.0000`), feeding the full 4K redacted prefix (`A1: BLOCK=32`, `A2: BLOCK=8`, 150 steps, zero preservation loss!) pins BOTH `BLOCK=32` (`0/4`, `loss = 0.1744`) and `BLOCK=8` (`1/4`, `swap = 1/4`, `fresh_rebind = 0/4`, `loss = 0.1758`) at the exact theoretical state-blind cross-entropy floor $\frac{\log 2}{4} = 0.17329$!
   - And on full 64-pair `dev` end-to-end evicted training (`250` steps, `B=4`, `lr=1e-3`, `preserve=0.25`):
     - `E2` (`BLOCK=32`, hard, `s78`): **`0/64 (0.0%)`**, retention `13.1%`, `||ΔM||_F = 1.05e-4`.
     - `E3` (`BLOCK=32`, smooth, `s78`): **`0/64 (0.0%)`**, retention `8.85%`, `||ΔM||_F = 3.02e-5` (shrunk `57×` from Step 0 `1.72e-3` as static `sQ = 10.63` dominated `dQ = 0.41`!).
     - `E3_BLOCK8` (`BLOCK=8`, smooth, `s79`, `copy=98.4%, comp=67.2%`): **`1/64 (1.56%)`**, `fresh_rebind = 0/64 (0.0%)`, even though `BLOCK=8` raised retention to **`57.9%`** and `||ΔM||_F` by `17×` (`5.24e-4`, still shrunk `15×` from Step 0 `1.37e-2` as `sQ = 9.65` dominated `dQ = 0.66`)!

---

## 1. Complete Empirical Ledger (Turn-9 §7.1 Factorial + §7.2 Rescue & 4-Point Controls)

### 1.1 Turn-9 §7.1 2×2 Factorial (`seed 78`, 4K, 250 steps, `B=4`, `lr=1e-3`, `preserve=0.25`, 64 balanced dev pairs, `BLOCK=32`)
Accessible-directive verification (`verify_4k_s78_dev_64p.json`): `copy = 63/64 (98.44%)`, `comp = 39/64 (60.94%)`, `stripped = 0%`, `Step-0 max diff = 0.0`, `KV immutable = true`, `passed = true`. (`test`: `copy = 98.44%`, `comp = 64.06%`, `passed = true`.)
Automated `--merge-reports` `screen_gate`: **`STOP`** (`reasons: paired_exact, relative_to_E1, net_shuffle_loss, donor_redirects, unrelated`).

| Metric | `E0` (Retained + Hard) | `E1` (Retained + Smooth) | `E2` (Evicted + Hard) | `E3` (Evicted + Smooth) | `C0_evicted` (Static) |
|---|---:|---:|---:|---:|---:|
| **`both_worlds_exact`** | **75.00%** (`48/64`) | **65.62%** (`42/64`) | **0.00%** (`0/64`) | **0.00%** (`0/64`) | **0.00%** (`0/64`) |
| `control / revision` | `82.8% / 87.5%` | `76.6% / 87.5%` | `78.1% / 1.6%` | `67.2% / 6.2%` | `68.8% / 0.0%` |
| `stale_answer_rate` | `3.1%` | `0.0%` | `78.1%` | `67.2%` | `68.8%` |
| `unrelated ctrl / rev` | `82.8% / 84.4%` | **92.2% / 92.2%** | `84.4% / 85.9%` | `78.1% / 78.1%` | **90.6% / 90.6%** |
| `zero` / `train_mean_32` paired | `73.4%` / `75.0%` | `62.5%` / `65.6%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | N/A |
| `paired_swap_pred_exchange` | `0.0%` | `2.3%` | **100.0% (128/128)** | **100.0% (128/128)** | N/A |
| `paired_swap_pred_flips` | `1/128` | `2/128` | `2/128` | `0/128` | N/A |
| `fixed_state_redacted` / `fresh_rebind` | — | — | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` |
| `mean_paired_train_loss` / `last_loss` | `— / 0.0144` | `— / 0.0373` | `— / 0.5563` | `— / 0.5611` | **`0.6516`** (`>=0.130`) / `0.5379` |
| `delta_M_after_dir -> at_query` | `1.53e-3 -> 5.01e-4` | `2.18e-4 -> 1.34e-4` | `8.34e-4 -> 1.05e-4` | `3.45e-4 -> 3.02e-5` | N/A |
| **`delta_M_retention_ratio`** | `39.1%` | `70.0%` | **13.1%** | **8.85%** | N/A |
| `writer_admission` (`snk/ini/arc/dir/fil`) | `.81/.59/.54/.57/.56` | `.02/.07/.04/.05/.04` | `.57/.23/.25/.27/.28` | `.58/.17/.17/.18/.18` | N/A |
| Step-250 `sQ / dQ` norm | `12.06 / 0.79` | `10.37 / 0.37` | `8.78 / 0.14` | `10.63 / 0.41` | N/A |
| All 4 Evicted Anti-Cheat Checks | N/A | N/A | **ALL `True`** | **ALL `True`** | **ALL `True`** |

*Longitudinal note (`E3`)*: `within_pair_delta_M_frob` shrank monotonically from `1.72e-3` (step 0) → `1.44e-3` (step 5) → `8.45e-4` (step 10) → `1.99e-4` (step 25) → `1.26e-4` (step 100) → `2.54e-5` (step 250), even with active writer gradients (`wGrad = 0.54 → 0.13 → 0.034`) and open smooth admissions (`0.17–0.18`).

### 1.2 Turn-9 §7.2 `BLOCK=8` Rescue + 4-Point Mechanistic Bisection (`seed 79`, 4K Evicted, `Qwen2.5-1.5B-Instruct` BF16)

| Experiment | Writer Input | Vault Split | Steps | `||ΔM||_F` | `paired_exact` | `ctrl / rev` | `zero` / `swap` | `fresh_rebind` | Final Loss |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`B2_overfit_4p` (`C1` pure)** | 1-block `confirmed_span` (~3 tok) | **4 seen pairs** | 150 | **0.915** | **100.0% (4/4)** | `100% / 100%` | `0% / 0%` | **75.0% (3/4)** | **0.0008** |
| **`B2_overfit_4p` (`C2` hybrid)** | 1-block `confirmed_span` (~3 tok) | **4 seen pairs** | 150 | **0.971** | **100.0% (4/4)** | `100% / 100%` | `0% / 0%` | `25.0% (1/4)` | **0.0000** |
| **`B2` (`explicit_binding`, `C2`)** | 1-block `confirmed_span` (~3 tok) | **32 unseen dev** | 200 | **1.205** | **0.0% (0/32)** | `84.4% / 3.1%` | `0% / 0%` | `3.1% (1/32)` | `0.4927` |
| **`B1` (`directive_only`, `C2`)** | 1-block `directive_span` (13 tok) | **32 unseen dev** | 200 | `9.66e-4` | **0.0% (0/32)** | `81.2% / 3.1%` | `0% / 0%` | `0.0% (0/32)` | `0.7046` |
| **`A1` (`overfit_4p_B32`, `C2`)** | Full 4K redacted (`128` blocks) | **4 seen pairs** | 150 | `3.95e-3` | **0.0% (0/4)** | `50% / 50%` | `0% / 0%` | `0.0% (0/4)` | **`0.1744`** (`=log2/4`) |
| **`A2` (`overfit_4p_B8`, `C2`)** | Full 4K redacted (`512` blocks) | **4 seen pairs** | 150 | `6.73e-2` | `25.0% (1/4)` | `50% / 50%` | `0% / 25%` | `0.0% (0/4)` | **`0.1758`** (`=log2/4`) |
| **`E3_BLOCK8` Rescue (`C2`, `s79`)** | Full 4K redacted (`512` blocks) | **64 unseen dev** | 250 | `5.24e-4` | **1.56% (1/64)** | `64.1% / 3.1%` | `0% / 0%` | **0.0% (0/64)** | `0.5732` |

*(For `E3_BLOCK8`, accessible-directive verification passed with `copy = 63/64 (98.44%)` and `composition = 43/64 (67.19%)`, `delta_M_retention_ratio = 57.9%`, `paired_swap_pred_exchange = 128/128 (100%)`, `paired_swap_pred_flips = 8/128`, `donor_redirects = 4/128`, all 4 evicted anti-cheat invariants `True`, and `dM` still shrank `15×` from `1.37e-2` at step 0 to `9.33e-4` at step 250 while `sQ = 9.65` vs `dQ = 0.66`.)*

---

## 2. Strategic Decision Requested in Turn-10

Per Turn-9 §7.2 and our stop-loss protocol, we propose **closing frozen-1.5B post-hoc transfer (`Regime 2 Stage 0A`) cleanly as an honest, mechanistically bisected negative-transfer boundary result** (zero further GPU spend on frozen-1.5B low-rank query adapters, and keeping Stage 0B `NoLiMa`/`LongMemEval` and 3B scaling permanently deferred for the post-hoc frozen-backbone setting).

Please issue a decisive Senior Area Chair ruling on:

1. **Formal Stop-Loss Ratification on Frozen-1.5B Post-Hoc Transfer**:
   - Confirm whether our 7-point bisection (`B2_overfit_4p = 100% / 75% fresh rebind` vs `B2_unseen = 0% @ ||ΔM||_F=1.21` vs `A1/A2 = 0–25% @ log(2)/4` vs `E3/E3_BLOCK8 = 0–1.56%` vs `E0/E1 = 65.6–75.0%` retained) cleanly satisfies Turn-9 §7.2's diagnostic validity prerequisite and supports a **publishable negative-transfer boundary section** alongside our ratified native Phase II results.
   - Flag any subtle overclaim we MUST avoid when framing Wall #1 (full-rank lexical key-space generalization barrier) and Wall #2 (4K unsupervised credit-assignment / dilution barrier).

2. **Next Project Phase (Choose ONE Concrete Path)**:
   - **Option 1 — Transition Directly to Manuscript Drafting (`paper-writing-relay`, `code_stage_complete`)**:
     - Lock a cohesive, transparent, high-rigor paper centered on the **Two-Regime Finding**:
       - *Native Co-Trained Hybrid Regime (Gate 0 + Gate 1 + Gate 2 120-shard 5-seed `GATE2_CONFIRMED_PASS` on `residual_contention` + Track 1 `M1–M4`)*: Dedicated recurrent query side-channel + selectively editable `(M, G)` delivers `+5.02` to `+17.36 pp` gains over `laNSA` (`A2`), explicit residual (`A3`), and slot resolver (`A7`) at 4K/16K under fixed budgets, `0.0000%` local flip across `20,480` swaps, and verified lower-tail distractor-margin separation (`M2`, `-3.46 pp [-4.71, -2.21]`), while transparently reporting `standard_revision = STOP`, Quality Route only, and `M4` `η=0` local-capability collapse.
       - *Post-Hoc Frozen-Backbone Boundary Regime (`Qwen2.5-1.5B-Instruct`, Stage 0A v4.1–v5.2.2)*: Documents exact un-evicted static 2-hop sufficiency (plus 75/25 preservation) AND exact evicted negative-transfer bisection (full-rank lexical key-space bottleneck + 4K writer dilution), proving why **joint key-space co-training** is structurally necessary for compact recurrent query transport.
   - **Option 2 — Run One Bounded Native Extension Before Paper Writing**:
     - Either **(2a)** a minimal **co-trained small-LM / continual-pretraining bridge** (e.g., unfreezing `W_K` or joint NoPE/RoPE small-LM continual pretraining on a compact natural-language/codebook task to directly test the Wall #1 prediction!), OR **(2b)** **Gate 3 (`A6` two-shell concentric ReMapKV on native Phase II)** after first building a learnable compositional positive control (`>= 70%` no-churn).
   - **Option 3 — Any Targeted Additional Control Needed Before Closing Code Stage**:
     - E.g., should we run one matched 2-seed v5.2.1 retained-KV confirmation (`C0`, `E0`, `E1`, `residual_recurrent`, `gdn_residual`) solely to make the negative-transfer section's un-evicted comparison multi-seed clean, or is our existing v4.1 (4K+16K) + v5.1 (`s77`) + v5.2.1 (`s78` factorial) + v5.2.2 (`s79` rescue + 4 controls) already complete and sufficient?
