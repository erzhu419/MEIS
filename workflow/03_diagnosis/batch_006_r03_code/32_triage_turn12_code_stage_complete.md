# Turn-12 Neon Triage & Formal Code-Stage Closure (`code_stage_complete`)

**Date**: 2026-12-29  
**Source Ruling**: `workflow/03_diagnosis/batch_006_r03_code/32_web_turn12_diagnosis.md` (`6.3 Astra Pro` max, `373.7s`, `29,882` chars, `model_downgrade_suspected = false`)  
**Verdict**: **UNANIMOUS `code_stage_complete: APPROVED` -> Ready for `paper-writing-relay`**

---

## 1. Decision Summary (100% Aligned with Turn-12 SAC Ruling)

| Item | Neon Triage Decision |
|---|---|
| Turn-11 §7 Stop-Loss on Regime 2 `NoPEPageRouter` preservation repairs | **RATIFIED — STOP** (no 3rd canary, no Stage C/D GPU burn, no Stage 0B `LongMemEval`/`NoLiMa` in this paper, Gate 3 `A6` remains HOLD) |
| Optional 15-min frozen-feature geometry probe | **SKIPPED** (per §3, raw cosines cannot disambiguate optimizer vs. representation; the elementary query-blind CE/accuracy bounds in §2.1 are strictly sharper) |
| Code Hub status | **`code_stage_complete: APPROVED`** -> Transition to **`paper-writing-relay`** |
| Working Title & Framing | **ReMapKV: Selective Address Revision over Immutable Evidence under Residual Contention** (~70–75% Native Phase II + `M1–M4` centerpiece; ~25–30% Frozen Pretrained Boundary + evaluation methodology finding) |

---

## 2. All Mandatory Scientific-Integrity & Manuscript-Hygiene Fixes Completed

Every single Turn-12 §2, §4, and §8 hygiene item has been resolved and verified offline before closing Code Hub:

1. **`P1-02` Row-Level JSONL Provenance Restored (`1.89 MB` total compressed, exact SHA-256 verified)**:
   - Archived all four per-example JSONLs as `.jsonl.gz` alongside their summary JSONs (decompressing bit-for-bit to the exact recorded `examples_sha256` hashes):
     - `stageB_s81_b1_remapkv_examples.jsonl.gz` -> `3a634b5aa2dc...` (`sha_match = True`)
     - `stageB_s81_b2_baselines_examples.jsonl.gz` -> `da31026282cc...` (`sha_match = True`)
     - `stageB2_s81_b1_remapkv_latch_examples.jsonl.gz` -> `11f8bbca102e...` (`sha_match = True`)
     - `stageB2_s81_b2_baselines_latch_examples.jsonl.gz` -> `240b43037704...` (`sha_match = True`)
   - Committed deterministic offline verification script `remapkv/regime2/analyze_stageB_forensics.py` and generated `remapkv/runs/regime2_stage0a/turn11_stageB_s81_repair2_latch/stageB_forensic_tables.json`.
2. **Exact Initial-Order Statistic `A_second` Computed (Correcting §2.3 Gap)**:
   - Reconstructing `cell.init_first` deterministically from `stage0a_benchmark._design_cell`:
     - **`a4_wy` (Canary #2, 4K final)**: `M_I A_second = 127/128 (99.22%)`, `A_first = 0/128 (0.00%)`, `other = 1/128` (`unrel_acc | u_2nd = 63/64 [98.4%]` vs `u_1st = 0/64 [0.0%]`). Canary #1 `a4_wy`: `126/128 (98.44%)`.
     - **`a4_innov` (Canary #2, 4K final)**: `M_I A_second = 76/128 (59.38%)`, `A_first = 48/128 (37.50%)`, `other = 4/128` (`unrel_acc | u_2nd = 37/64 [57.8%]` vs `u_1st = 23/64 [35.9%]`) — importantly correcting the Turn-12 draft's overgeneralization that `a4_innov` also picked the second-listed entity `96.9%` of the time!
     - **`query_blind` (Canary #2, 4K final)**: `M_I A_second = 116/128 (90.62%)`, `A_first = 9/128 (7.03%)`.
3. **Elementary Query-Blind Bounds Independently Verified (§2.1 — Adopted as Manuscript Proposition)**:
   - Under equal-weighted `(ce_t + ce_u) / 2` with distinct gold pages $t \neq u$, any exactly query-independent router satisfies $\mathcal{L}_{\mathrm{blind}} \ge \log 2 \approx 0.693147$ and $A_{\mathrm{balanced}} \le 50\%$.
   - Verified on Repair Canary #2 (`stageB_forensic_tables.json`):
     - `a4_wy`: 4K balanced routing = **`257/512 = 50.20%`** (`192/256` target + `65/256` unrelated — exceeding exact query-blind ceiling by 1 directional hit), 16K = `61/128 = 47.66%`; training minibatches below $\log 2$: **`34/2,000`** (`13/100` in final 100 steps, minimum **`0.61631`** at step `1698`).
     - `a4_innov`: 4K `223/512 (43.55%)`, 16K `53/128 (41.41%)`, `0/2,000` below $\log 2$ (min `0.71887`).
     - `query_blind`: 4K `245/512 (47.85%)`, 16K `57/128 (44.53%)`, `0/2,000` below $\log 2$ (min `0.70689`).
     - `a2_gdn`: 4K `34/512 (6.64%)`, 16K `2/128 (1.56%)`, `0/2,000` below $\log 2$ (min `1.90918`).
4. **`P1-01` Stage A Independent Audit Provenance Corrected**:
   - Use exact attribution: *"The independent delta re-audit (`30_codex_stageA_delta_reaudit.md`) verified the principal correctness repairs and recorded two residual items (`P0=1, P1=1`) concerning finite-panel ordering imbalance and an 8.2% CUDA overhead; project triage (`30_triage_stageA_pass.md`) subsequently accepted both residual items before diagnostic runs."*
5. **Native & Pretrained Wording Hygiene Locked for `paper-writing-relay`**:
   - **Native Phase II 16K**: Explicitly trained at `16,384` tokens (`3,000` steps) — NEVER call Native 16K "zero-shot extrapolation" (only Regime 2 `NoPEPageRouter` evaluates 4K-trained checkpoints at 16K zero-shot).
   - **Native `standard_revision`**: Positive `+2.080 pp [+0.91, +3.25]` (4K) and `+2.520 pp [+1.03, +4.01]` (16K), below the preregistered `+5 pp` threshold (`GATE2_CONFIRMED_STOP`) — NEVER call it a "tie".
   - **Native local interference**: Active state-swap flips = `4/20,480` at 4K and `0/20,480` at 16K, with nonzero measurable KL — describe as *reduced interference / near-zero local flip*, NEVER *exact functional invariance*.
   - **Pretrained terminology**: Withdraw *"rank-one memory collapse"*, *"permanent query-blind attractor"*, *"zero filler drift/forgetting"*, *"frozen feature geometry as the isolated cause"*, *"joint co-training necessity"*, and project-wide *"zero test exposure"*. Use *"single-slot-like retrieval behavior"*, *"strong recency-dominated retrieval under crossed updates (noting positional confounding)"*, *"no measurable net decline in unrelated top-1 accuracy across evaluated filler intervals"*, *"learned token-role-dependent latch activation without successful joint retrieval"*, *"stalled under the tested optimization configuration"* (GDN), *"no Stage B router evaluation on the held-out test split"* (disclosing earlier seed-78 `verify_v5_2_1_4k_s78/test` oracle verification), and explicitly distinguish `route` (`24/32 = 75.0%`), `copy_gen` (`22/32 = 68.8%`), and `frozen_gen` (`6/32 = 18.8%`).
   - **Probe 4c**: Downgraded to exploratory target-revision evidence with unresolved shortcut susceptibility.
   - **Denominators**: Always state exact panel denominators (`128` pairs / `64` quartets at 4K; `32` pairs / `16` quartets at 16K) and note the single `1/128` legacy-4K `J4` hit on repaired `a4_wy`.

---

## 3. Frozen-File Integrity Certification (`HEAD` Pre-Paper Freeze)

All 5 frozen production/benchmark files remain bit-for-bit verified unchanged:
- `remapkv/core.py`: `11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76`
- `remapkv/phase2_benchmark.py`: `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`
- `remapkv/regime2/rope_adapter.py`: `a806360fac1b2e386d20c93296e8a0383fc29210950eff8ec9a44d87c3a70215`
- `remapkv/regime2/stage0a_benchmark.py`: `c2ac3348fbaa227cf96cbc0c90f7dd5aa570af3969a4404589d0f08d45658c18`
- `remapkv/regime2/stage0a_runner.py`: `56e7a96fce7ac452b26a1acb6b677aad6ac1649b5eabf0d0d6e3bcc24a5704f6`
