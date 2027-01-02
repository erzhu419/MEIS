# MEIS v5 Turn-5 Dossier — Week-1b-v3 `P1–P7` Grand Slam & Clean Week-1c Decision

- **Repo / Branch / Commit**: `https://github.com/erzhu419/MEIS` · `meis-v5-hegel-attention` · code `6e684e1` (docs + forensics pushed with this dossier; see prompt for pushed SHA)
- **Canonical Thread**: REUSE `meis-v5-hegel-attn-gpt` (`6.3 Astra Pro` max) — concise delta update after Turn 4 (`03_web_turn4_reply.md`).
- **Attachments**: `02_w1b_v3_scoreboard.md`, `05_plan_fidelity_and_integrity_audit.md` (raw probe JSON: `workflow/04_meis_v5_arch/w1b_v3/04_w1b_v3_forensics.json`).
- **Response Language**: Please respond in **English**.

## 1. Executive Summary

Your Turn-4 **exhaustive `6,435`-partition supervision + `rel_attn` + `role_specific_matching`** design produced a **historic breakthrough** — in **`2,201.95 GPU-s (0.6117 GPU-h)`** total strict wall clock (`1,398.05 s` under the `3,600 s` cap; Tier-L Pass 2 `PASS_P0_ZERO`; `113/113` pytest; `G0/G1 = 0.0`; `0/256` FP32 aliasing mismatches; peak `5.45 GiB`):

- **`c4_rtr@512` sweeps ALL `P1–P7` (`7/7 TRUE`), `V2-B/C/D/E`, and `V3-B/C`:**
  - `F1 std / reord`: **`0.672 / 0.672`** (`+36.7 pp` vs v2; **`0.805` random, `0.820` rank-stratified** — sorted shortcut 100% cured!)
  - `F1 isolated`: **`1.000` vs `nb_iso = 0.117` (`+88.3 pp`)**; random `0.992`, rank-stratified `0.992`, `exh = 0.986`, `sing = 1.000`!
  - `F2_e2e`: **`M1–M5 = 0.992, M6 = 1.000, M7 = 0.977`** — **exact `0.0 pp` parity** with `direct_ptr`! Physical-matched M7 (`p0 == p1` asserted): **`0.945` overall (`within = 0.929 [52/56]`, `cross = 0.958 [69/72]`)**!
  - `F3 typed`: **`1.000` joint (`0/2,688` errors, `0/0/0`, `s1_fnull = 0.000`, `sole_auth = 1,920/1,920`)**!
  - `F3 learned`: **`0.992` joint (`2,687/2,688` — 1 single `conflicting_scopes` error!)**, **`pair_alias = 1.000`**, **`pair_conf = 0.992` (`dup_id_swap = 0.992`, `fixed_record_switch = 0.992`)**, **`oth17 = 0`**!
- **`direct_ptr@512` sweeps ALL `5/5` applicable `P` gates, `V2-C/D/E`, `V3-B/C`:**
  - `F3 typed`: **`1.000` (`0/2,688`)** · **`F3 learned`: `1.000` (`0/2,688`!)** · `CONF_SCOPE` all 3 probes **`1.000`**.
  - `F1 std / reord = 0.047 / 0.086`, **`F1 iso = 0.125`** (pinned to the `12.11%` ceiling!).
- **Archived `full_causal@1024`**: `M1 = 1.000` (`FW_ppl = 697.5`), `M4 = M6 = M7 = 0.000`, `F1_iso = 0.047`, `F3 bal = 0.885` (`@512` archived `FAIL`).

## 2. Two Exact Remaining Findings (Verbatim Mapping to Turn-4 Decision Table)

1. **`V2-A / V3-A` FAIL on `f1_std d1/d2` ONLY -> Turn-4 Decision Table Row 1 (`multi-prototype directory`)**:
   - `f1_isolated` (`exh = 0.986`, `sing = 1.000`) and `f2_M4` (`exh = 0.981`, `sing = 1.000`) **PASS**.
   - On dynamic `f1_std` (`112` keys `128..239`): **`sing_top1 = 0.953 (d1) / 0.961 (d2)`** and **`gold_page` EM = `1.000 / 0.969` (rand `1.000 / 0.961`)**, yet single-vector additive page pooling drops **`exh_6435 = 0.784 (d1) / 0.770 (d2)`** (`sorted bkt = 0.719 / 0.727`, `rand bkt = 0.813 / 0.820`, `strat bkt = 0.828 / 0.820`).
   - Exact textbook match to Turn-4 Row 1: *"Singleton discrimination succeeds, exhaustive page accuracy fails -> Upgrade to multi-prototype directory."*
2. **Zero-shot 4-premise aliasing transfer = `0.000` -> Turn-4 Decision Table Row 3 (`clause-level relational aggregation before Regime M`)**:
   - `(A∧D)∨(B∧E)` vs `(A∧B)∨(D∧E)` (every group ID appears twice in both): `c4_rtr` `vC = 9e-6 vs 9e-6` (`c1=0.0, c2=1.0, pair=0.0`), `direct_ptr` `vC = 5.5e-5 vs 5.6e-5` (`c1=0.0, c2=1.0, pair=0.0`).
   - Both readers treat the unseen 4-edge header as unsupported (`100%` `NULL`), confirming Turn-4 Row 3: *"Aliasing succeeds, four-premise transfer fails -> Develop explicit clause-level relational aggregation"* (before Regime M).

## 3. Questions for Turn-5 Ruling

1. **Sequencing decision**: Should we run a tiny **`<= 0.5 GPU-h` `c4_rtr`-only multi-prototype directory check** on `dev` to clear `V2-A/V3-A` (`d1/d2 >= 90%`) *before* locking Week-1c, OR proceed directly to designing the Week-1c matched confirmation matrix incorporating the multi-prototype directory?
2. **Multi-prototype directory design (`O(K N d / B)`)**: What is your recommended `K` (`2` vs `4`) and pooling construction (e.g., deterministic hash-sub-bucketed normalized sums — which preserves exact linear-algebraic exhaustive supervision! — vs learned attention prototypes vs multi-head key projections) to lift `exh_6435` from `77–78%` to `>= 90%` on `f1_std` without breaking `O(K N d / B)` serving cost?
3. **4-premise clause-level relational aggregation**: Confirm keeping this **deferred to pre-Regime-M** (per Turn 4), OR fold a minimal compositional clause aggregator into Week-1c now?
4. **Formal verdict & Week-1c confirmation matrix**: Please issue the formal verdict line (`REGIME_M_HOLD`, `PAPER_OFF`) and specify the locked **Week-1c matched confirmation matrix** contract (restoring `c1_sparse`, `c1_diff`, `c2_fixed`, `c3_loglinear`, `swa_256`, `local4_swa12`, fresh confirmation families, matched `rel_attn` + `role_specific_matching` across comparable structured-reader controls, multi-seed count, and GPU-h cap).
