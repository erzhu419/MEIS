# Turn-7 Triage Decision — `exp/quotient-wormhole`

- **Date**: 2026-12-31
- **Branch / Base SHA**: `exp/quotient-wormhole @ f1322e7be95f810926ff05bd12a0d7ef4d3e9863` (code SHA `730e5c2688eb26ea25334964cd09107e1ea16fec`)
- **Frozen Mainline**: `meis-v3-hegel-kv @ 6f627e5e5d929f04f8fb7c8fba4fae1c21f7c9ba` (**0 diff** on `remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/executor.py`)
- **Turn-7 Source**: `workflow/02_quotient_wormhole/05_web_turn7_reply.md` (`meis-v3-hegel-kv-gpt`, `VERDICT: OPTION_1_FOLD_IN_AFTER_MINIMAL_BATCH`)

---

## 1. Verdict Acceptance

**ACCEPT `OPTION_1_FOLD_IN_AFTER_MINIMAL_BATCH`.**
We fold `m4_quotient_portal` into the MEIS v3 manuscript under a new subsection (*"When Do Lateral Connections Help?"*, upgrading Table 3's R3 panel) **after** executing the tightly bounded 14-job closing batch (5 full 128-pair checkpoint replays + 4 missing `OFF`/`sham` fits + 5 `m4_vanilla_aligned_AK` init controls) on unlocked Ampere hosts (`jtl110gpu`, `jtl110gpu2`), while keeping `6f627e5` frozen and zero edits to `hegelkv/` or `remapkv/` source code.

---

## 2. Code-Verified Confirmation of Turn-7 Corrections

1. **Weighted Tolerance Identity (Score-Disagreement Clipping)**:
   - Confirmed against `hegelkv/quotient/m4_quotient.py`: in a two-member class with base scores $b_u, b_v$, shared weight $w$, and $\epsilon = -\log w \ge 0$, $\tilde b_u = \max(b_u, b_v - \epsilon)$ and $\tilde b_v = \max(b_v, b_u - \epsilon)$ satisfy the exact identity $|\tilde b_u - \tilde b_v| = \min(|b_u - b_v|, \epsilon)$.
   - With $\tau \ge 0.25$ and cosine similarity $\le 1$, $w \le \sigma(6) \approx 0.997527$, so minimum residual toll is $\approx 0.002476$.
   - Manuscript terminology lock: **weighted quotient-inspired portal routing** (with exact $d=0$ quotient identification presented as the limiting construction).

2. **Stronger Initialization & RNG-Order Confound (`executor.py:878-889`)**:
   - Confirmed: `QuotientDirectory` subclasses `_Directory` and `PoincareQuotientGeometry` is passed explicitly as `geometry`, so under `self.topology.lateral == True`, `HegelKVExecutor.__init__` executes **both** `self.address.weight.copy_(self.context.weight)` **and** `self.topology.key.weight.copy_(eye)`.
   - Moreover, `build_quotient_arm` constructs `QuotientDirectory` before `HegelKVExecutor.__init__`, shifting RNG draw order relative to `m4_vanilla`.
   - Resolution: Queue C (`m4_vanilla_aligned_AK`, `s301–s305`) constructs ordinary `m4_vanilla` with its original RNG order, then applies solely those two tensor ops (`address.weight <- context.weight`, `topology.key.weight <- eye`) and asserts `changed == ["address.weight", "topology.key.weight"]` with zero CPU RNG consumption.

3. **Co-Adaptation Accounting Identity & Prefix-vs-Full Cohort**:
   - Confirmed against `hegelkv/executor.py:2053-2084` and `hegelkv/train_eval.py`: `all_off` disables physical portals while leaving vertical peer scoring enabled and ran only on the 32-pair diagnostic prefix, whereas `quotient_off` disables both on all 128 pairs.
   - Confirmed accounting identity on matched 128-pair observations: $(P - \mathrm{OFF}) = (P - q_{\mathrm{off}}) + (q_{\mathrm{off}} - \mathrm{OFF})$.
   - Verified `audit_scoreboard.py` reconstruction on `03_pilot_scoreboard.md`: 16K matched 3-seed `P - OFF = +0.846 ± 1.204 pp`, `q_drop = +2.105 ± 0.424 pp`, `q_off - OFF = -1.259 ± 1.521 pp`; `OFF` 32-pair prefix `2186/2304` (`94.88%`) vs implied 96-pair tail `6353/6912` (`91.91%`); worst-case 5-seed `B/E` lower bound `(129 - 4)/2560 = 4.88 pp`.
   - Resolution: Queue A (`A_replay_5`) replays all 5 completed step-1600 `m4_quotient_portal` checkpoints over all 128 pairs (`--interchange-pairs 128`) and logs per-query provenance to `queries.jsonl` to separate prefix vs tail and classify `s303`'s 4 `df_flips` (plus any tail `df_flips`).

4. **Three Manuscript Framing Guards**:
   - Claim fewer **aggregate** cycle rejections (~4.89×, tracking ~4.93× fewer hops), not intrinsically safer per-hop traversal.
   - Claim **selective physical traversal** on R4 and R6 (vertical override rates remain nonzero: `6.70%` / `3.90%` at 16K).
   - Keep R6 paired routing strictly distinct from Turn-6 generated-code reader results.

---

## 3. Verified Remote Checkpoint Host Mapping & Digests (Exact Pinning for Queue A)

All 5 pilot `m4_quotient_portal` step-1600 checkpoints (`ckpt_latest.pt`, 1.7 MB each) are verified on their original training hosts:

| Seed | Host | Remote Path | SHA256 |
|---:|---|---|---|
| `301` | `jtl110gpu` | `/home/erzhu419/mine_code/MEIS_quotient/hegelkv/runs/quotient_pilot/R3/m4_quotient_portal_s301/ckpt/ckpt_latest.pt` | `dd9670691c7325d756988395e803c846d57334baf340f66b60faa04913f8b41f` |
| `302` | `jtl110gpu2` | `/home/erzhu419/mine_code/MEIS_quotient/hegelkv/runs/quotient_pilot/R3/m4_quotient_portal_s302/ckpt/ckpt_latest.pt` | `4d70a8acdec2200325e6c4852672fcbe128746ffccb1f3534230657725e642c3` |
| `303` | `jtl110gpu` | `/home/erzhu419/mine_code/MEIS_quotient/hegelkv/runs/quotient_pilot/R3/m4_quotient_portal_s303/ckpt/ckpt_latest.pt` | `acf303cc350a4abc495e22944ad7424682c1906c3d4aada3da977ec1c14a7f03` |
| `304` | `jtl110gpu` | `/home/erzhu419/mine_code/MEIS_quotient/hegelkv/runs/quotient_pilot/R3/m4_quotient_portal_s304/ckpt/ckpt_latest.pt` | `07544ad4c525bd4fc6f2979f32b8c145296413373ab47268b1f6adea22204b1a` |
| `305` | `jtl110gpu2` | `/home/erzhu419/mine_code/MEIS_quotient/hegelkv/runs/quotient_pilot/R3/m4_quotient_portal_s305/ckpt/ckpt_latest.pt` | `393ff78c1e7c254a2543ce70c7fb28a5c35c644989827e10d369df8acbd3a1c3` |

---

## 4. Two-Wave Closing Execution Plan (14 Ampere Jobs, Zero Code Edits)

- **External Wrapper**: `attachments_turn7/MEIS_T7_Closure_extracted/MEIS_T7_closure/T7_entry.py` staged identically to `/home/erzhu419/mine_code/MEIS_T7_closure/T7_entry.py` on both `jtl110gpu` and `jtl110gpu2`.
- **Wave 1 (`T7_wave1_canary_6.jsonl`, 6 jobs)**:
  - `R3_replay_s303` (pinned `jtl110gpu`) — canary gate verifying exact `16384/0-32/BEDF` reproduction (`hop_queries=52, after_flips=22, df_flips=4, no_hop_flips=0, before-after=18, baseline_mismatch=0`) and `16384/0-128/BEDF` (`normal_correct=2877, normal-q_off=78`).
  - `R3_V_AK_s301` (`jtl110gpu`/`jtl110gpu2`) — canary gate verifying `changed == ["address.weight", "topology.key.weight"]`.
  - Queue B (`R3_OFF_s304`, `R3_OFF_s305`, `R3_sham_s304`, `R3_sham_s305`).
- **Wave 2 (`T7_wave2_rest_8.jsonl`, 8 jobs, launched ONLY after Wave 1 passes 100%)**:
  - `R3_replay_s301`, `R3_replay_s304` (pinned `jtl110gpu`).
  - `R3_replay_s302`, `R3_replay_s305` (pinned `jtl110gpu2`).
  - `R3_V_AK_s302`, `R3_V_AK_s303`, `R3_V_AK_s304`, `R3_V_AK_s305` (`jtl110gpu`/`jtl110gpu2`).
- **Skipped / Deferred (per Turn-7 ruling)**: R6 `portal_OFF` (skip), RC5 `m2_hegel` recursive descriptor norm (defer), `glued` 2×2 diagnostic (defer).
- **Locked Principal Endpoint**: 16K 128-pair OOD accuracy, seed-paired `P - OFF` (`n=5`). Secondary: 4K `P - OFF`, 16K Branch E `P - OFF`, `P - sham`, `sham - OFF`, 3-term initialization decomposition `(V_AK - V) + (OFF - V_AK) + (P - OFF)`, and co-adaptation identity `(P - q_off) + (q_off - OFF)`.
