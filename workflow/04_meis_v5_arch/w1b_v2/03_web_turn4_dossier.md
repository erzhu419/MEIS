# MEIS v5 Turn-4 Dossier — Week-1b-v2 Results, Shortcut Exposure & Next Micro-Step

- **Repo / Branch / Commit**: `https://github.com/erzhu419/MEIS` · `meis-v5-hegel-attention` · code `7c7e43a` (docs + forensic probe pushed with this dossier; see prompt for pushed SHA)
- **Canonical Thread**: REUSE `meis-v5-hegel-attn-gpt` (`6.3 Astra Pro` max) — concise delta update after Turn 3 (`03_web_turn3_reply.md`).
- **Attachments**: `02_w1b_v2_scoreboard.md`, `05_plan_fidelity_and_integrity_audit.md` (raw probe JSON on disk: `workflow/04_meis_v5_arch/w1b_v2/04_w1b_v2_forensics.json`).
- **Response Language**: Please respond in **English**.

## 1. Executive Summary

Week-1b-v2 executed **100% faithfully** (`Tier-L PASS_P0_ZERO`, `97/97` pytest on `jtl311linux`, `7/7` GPU tasks succeeded, strict scheduler wall clock **`2,849.55 GPU-s = 0.7915 GPU-h <= 3,600.0 s`**, `750.45 s` headroom, `G0/G1 = 0.0`, peak `5.45 GiB`).

**Three massive wins:**
1. **`c4_rtr` jumped dramatically across every core benchmark**:
   - `F1 isolated`: `0.562 -> 1.000` vs `nb_iso = 0.094` (**`+90.6 pp` causal drop**, `P4 = PASS`!).
   - `F2_e2e M3–M6`: `0.672 -> 0.938` (**`+26.6 pp`**), `M7`: `0.648 -> 0.922` (**`+27.4 pp`**), `F2_ctrl`: `1.000 / 1.000 / 1.000 / 1.000 / 0.984`.
   - `F1 std / reord`: `0.172 -> 0.305` (probe `d1=0.344, d2=0.359`), and **`V2-B` PASSED** (`force_gold_page_only`: **`d1 = 0.742, d2 = 0.672 >= 0.60`**; existing `sum` beats `final_link 0.570` and `path_mean 0.523` on `d2`!).
   - `F3 typed`: **`joint = 0.898` (`+21.8 pp`), `bal = 0.997` (`0/0/0` errors)** — `0` errors on 7 of 8 cases (`chain/alternative/circular/deleted_edge/version_replacement/conflicting_scopes/same_payload`), only `13` false-`NULL` vetoes on `aliasing_s1` (`sole_host_authorized = 1,920/1,920 = 100.0%` on both readers!).
2. **`full_causal@1024` passed `P1` (`M1 = 1.000`, `FW_ppl = 697.5`)** while collapsing completely under interference (`M4 = 0.000, M6 = 0.000, M7 = 0.000, F1_iso = 0.047`) — giving a textbook causal contrast vs `c4_rtr` (`M4 = M6 = 0.938, M7 = 0.922, F1_iso = 1.000`) and `direct_ptr` (`M1–M6 = 1.000, F1_iso = 0.125`).
3. **Every single remaining failure mapped cleanly onto Turn 3's exact diagnostic table!**

## 2. Gate Matrix (`P1–P7` + `V2-A..V2-E`)

| Gate | Status | Key Numbers |
| --- | :---: | --- |
| `P1 / P2 / P4* / P5 / P6 / P7` | **PASS** | `M1=1.0/1.0/1.0(@1024)`, `ctrl M4=1.0/1.0`, `iso=1.0 vs 0.094*`, `typed bal=0.997/0.991`, `lrn bal=0.889/0.895`, `2,849.55 s` |
| `P3` (`c4 F1 std/reord >= 50%`) | **FAIL** | `0.305 / 0.305` (probe `d1=0.344, d2=0.359`); `V2-B` gold-page-only **`0.742 / 0.672`**! |
| `V2-A` (`c4 bkt >= 90%`) | **FAIL** | `d1=0.531, d2=0.531, iso=1.000, M4=0.938` (`tau=13.556, tie=0.0`) |
| `V2-B` (`gold_page >= 60%`) | **PASS** | `d1=0.742, d2=0.672` (`sym_gp=0.977/0.984`) |
| `V2-C` (`c4 M4 >= 90%, <=5 pp gap`) | **FAIL (marginal)** | `0.938` vs `direct_ptr 1.000` (`6.2 pp` gap) |
| `V2-D` (`pair_alias >= 80%, fnull <= 5%`) | **FAIL** | `pair=0.047/0.023`, `typed s1_fnull=0.102/0.258` (`full_causal@1024 pair=0.008`) |
| `V2-E` (`learned joint >= 25%`) | **FAIL** | `c4=0.000`, `dp=0.008` |

## 3. Three Exact Remaining Bottlenecks (Directly Mapping Turn-3 Decision Table)

1. **Sorted-partition shortcut in the page directory (`random_repartition_probe`) — explains `P3`/`V2-A` AND exposes a shortcut in `P4`/`V2-C`**:
   - **`f1_isolated`**: sorted `bkt = 1.000 (pG=0.999, mrg=9.589)` -> **random re-partition `bkt = 0.570 (pG=0.557, mrg=2.113)`**.
   - **`f2_M4`**: sorted `bkt = 0.938 (pG=0.924, mrg=5.973)` -> **random re-partition `bkt = 0.617 (pG=0.607, mrg=1.884)`**.
   - **`f1_std d1/d2`**: sorted `bkt = 0.531 (mrg=0.493)` -> random re-partition `0.594 / 0.570 (mrg=0.573 / 0.511)`.
   - Because training always sorted pages by integer key (`header_token_ids[-1]`), the normalized additive directory learned a low-vs-high hyperplane on fixed-range tasks (`f1_isolated`, `f2_M4`) rather than true set-membership matching, failing on dynamic `f1_std` (`112` random keys `128..239`).
   - Meanwhile **`V2-B` passed** (`d1=0.742, d2=0.672`, `sum` beats `final_link 0.570` and `path_mean 0.523` on `d2`), confirming `_binding_vectors` should stay frozen!
2. **`F3 learned aliasing` still blind even with 1-layer intra-header attention AND `full_causal@1024`**:
   - `c4_rtr`: `vC(s1) = 0.5171 vs vC(s2) = 0.5158` (`pair_alias = 0.047`, `s1_fnull = 0.102`).
   - `direct_ptr`: `vC(s1) = 0.4175 vs vC(s2) = 0.4201` (`pair_alias = 0.023`, `s1_fnull = 0.258`).
   - `full_causal@1024`: `alias = 0.496`, `pair_alias = 0.008`, `s1_fnull = 0.594 vs s2_null = 0.586`.
   - Root cause hypothesis: **token-equality induction under low sample density** — only `1` aliasing world per tier per update (`2`/update across `128 × 127 = 16,256` random group ID pairs `range(128, 256)`), plus single-layer attention followed by mean-pooling washes out the crisp equality bit `1[t[7] == t[10]]`.
3. **`F3 learned conflicting_scopes` — #1 non-aliasing error across ALL 3 arms** (`125 / 127 / 144` errors):
   - `c4_rtr`: `s1 = 0.867, s2 = 0.148`; `direct_ptr`: `s1 = 0.859, s2 = 0.133`; `full_causal@1024`: `s1 = 0.469, s2 = 0.406`.
   - Look at `f3_atms_revision.py:139`: record `C` has `[scope, node_id["C"], node_id["C"], ...]` (target ID **twice**), while `X` has `[other_scope, node_id["C"], node_id["X"], ...]` (target ID **once**). Both are `is_valid_gt=True`, so `valid` cannot separate them — and mean-pooled header scoring matches `C` twice as strongly as `X`, ignoring `query_scope`! (Whereas `chain/alternative/circular/deleted_edge/version_replacement/same_payload` are ALREADY at `0–10` errors!)

## 4. Questions for Turn-4 Ruling

1. **Page directory shortcut cure (`<= 1.0 GPU-h` Week-1b-v3 micro-repair, or move to Week-1c design?)**:
   - Should we train the **normalized additive directory** with **random balanced page partitions during training** (eliminating integer-order shortcuts completely so `bkt` must learn true key-set membership, testing both sorted and random partitions identically!) — AND/OR upgrade `page_summaries` from linear normalized sum to a **learned-query / multi-prototype / Bloom-sketch directory** or **public destination-key exact-membership hash** (for structured Regime S)? Please compare how each option preserves semantic Regime M generalization!
2. **`F3 learned aliasing` & `conflicting_scopes` architectural vs representation repair**:
   - **Aliasing**: How should we enable crisp `g0 == g1` detection in `encode_addresses` without benchmark-specific hardcoding — e.g., (a) a **generic intra-header pairwise self-equality channel** (for every header position `p`, a public binary/cosine feature `max_{q != p} 1[tok[p] == tok[q]]` or `pairwise dot(e_p, e_q)` pooled via attention/max — works for ANY repeated symbol/clause-group/variable across Regime S & M!), vs (b) 2-layer intra-header attention + max-pooling + modest aliasing oversampling?
   - **Conflicting scopes**: Should we (a) teach scope matching cleanly via **role-specific query/header positional projections** (e.g., query token `0` `scope` explicitly bilinearly matched to header pos `0`, separating scope-binding from entity-matching in mean-pooled `encode_addresses`), without changing the `f3_atms_revision.py` benchmark generator? (Confirm we keep `f3_atms_revision.py` frozen so `C` vs `X` stays an honest hard test!)
3. **Budget & scope for Week-1b-v3 (`<= 1.0 GPU-h`)**: Should Week-1b-v3 run **`c4_rtr + direct_ptr` (`512u`) ONLY** (~`0.50 GPU-h` including probe!), reusing archived `full_causal@1024` (`P1=True, M4=M6=M7=0.0, FW_ppl=697.5`) as the dense reference to maximize iteration velocity?
4. **Formal verdict & Week-1c unlock path**: Please issue the formal verdict line (`HOLD_12_SLOT_RERUN`, `REGIME_M_HOLD`, `PAPER_OFF`), noting which exact `V2/V3` gates must flip to unlock the matched Week-1c confirmation matrix (restoring `c1_sparse`, `c1_diff`, `c2_fixed`, `c3_loglinear`, `swa_256`, `local4_swa12`).
