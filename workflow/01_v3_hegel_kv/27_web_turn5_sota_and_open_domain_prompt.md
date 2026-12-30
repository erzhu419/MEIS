Please respond strictly in **English**.

**Pre-send decision**: REUSE canonical thread `meis-v3-hegel-kv-gpt` (`6.3 Astra Pro` max) — Turn 5 milestone delta covering Wave-5 (`R6-v4` + `ES_confirm` + Option-1 `--route-warmup-steps 150`), the completed `202/202` External SOTA head-to-head benchmark (`Quest` / `SnapKV` / `Mean-Key` / `StreamingLLM` / `Full KV` vs `MEIS`), and the `LongMemEval-KU` `v1 + v2` causal stale-eviction ceiling diagnostic for **Task-2 open-domain dynamic routing co-design** on the exact same `meis-v3-hegel-kv` branch.

We want **constructive, bold, publication-grade engineering and positioning** — not timid conservatism. Since Turn 4 (`183ed79`), we closed every Turn-4 action item, cracked real frozen `Qwen2.5-1.5B-Instruct` `R6` from `0.00%` to `99–100%` routing (`12/12` converged checkpoints matching `Oracle-Page` end-to-end while ALL static SOTA & `Full KV` score `0.00%`), landed selective shallow early-stop (`m2_hegel`), ran a `202/202` external SOTA suite across 4 GPU servers (10 GPUs, 0 NaN/Inf, Tier-L `PASS_P0_ZERO`), and just finished a `v1 + v2` causal stale-eviction diagnostic on public `LongMemEval-KU`.

Attached (4 compact markdown scoreboards):
1. `22_master_final_scoreboard.md` (Turn-4 closures: 5-seed `Stage C` & `P4`, `P5_sketch` missing ablations, `MEIS_R5_two_mode.py` zero-GPU falsifier)
2. `24_r6v4_and_earlystop_scoreboard.md` (Wave-5 `R6-v4` + `ES_confirm`)
3. `25_r6v4_warmup_and_m2_edgesoff.md` (Wave-5 Option-1 `--route-warmup-steps 150` + `m2_hegel_edgesoff`)
4. `26_external_sota_quest_public_bench.md` (Full `202/202` External SOTA head-to-head on frozen `Qwen2.5-1.5B-Instruct`)

Frozen boundaries remain **0 diff** vs `6b63f81` (`remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`).

---

## Delta Summary Since Turn 4 (`183ed79`)

### 1. Turn-4 Closure Completed (`22_master_final_scoreboard.md`)
- **Zero-GPU `MEIS_R5_two_mode.py` falsifier** on the 3 final `M5` sketch seeds cleanly confirmed your effective binary `{D,B}` vs `{B,O}` modal controller hypothesis:
  - `L=4096`: `H7=0.2539`, `H2=0.2539` (`dH=0.0000`), `F7=0.2552`, `F2=0.2552` (`dF=0.0000`), `dU5=0.0016`
  - `L=16384`: `H7=0.2565`, `H2=0.2565` (`dH=0.0000`), `F7=0.2565`, `F2=0.2565` (`dF=0.0000`), `dU5=0.0000`
- **`P5_sketch` missing ablations (3-seed, 16K)**: `m5_hegel` (`70.21±2.49%`, `HV=0.2565±0.0090`) beats `m5_hegel_fullinval` (`67.84%`, `HV=0.1953`), `m5_hegel_noshare` (`55.46%`, `HV=0.2188`), and `m6_unified` (`47.27%`, `HV=0.1541`), all vs `b0_flat` `0.0430` / `b1_symtree` `0.0417` / `m5_vanilla` `0.0000`.
- **5-seed `Stage C` (`R3 compact` OOD, 16K)**: `b0_flat 93.96±1.13%` (`j_rt=1019`), `m4_vanilla 87.88±1.90%` (`j_rt=20`, **50.95× narrower**), `m4_hegel 76.91±3.37%` (`phys_drop=-0.44±1.13%`), `m2_hegel 70.39±11.78%` (`ic_e_s=0.9431`, `phys_drop=-1.80±1.98%`, `nh=0`), `m2_hegel_edgesoff 73.79±19.39%`, `m2_hegel_nodelta 60.79±12.93%`, `m2_hegel_shufflegauge 64.83±14.61%`, `m6_unified 63.98±24.04%` (higher variance across 5 seeds).
- **5-seed `P4` (`R4 native`, 16K)**: `m4_hegel_eucl 19.90±5.99%` (`4K: 25.36±8.88%`, `j_rt=28` vs `768`) vs `b0_flat 14.01±1.99%`, `m4_vanilla 15.18±5.67%`, `m4_hegel 10.96±2.15%`, `b1_symtree 10.47±1.75%`.

### 2. Wave-5 Breakthrough A — `R6-v4` + Option-1 `--route-warmup-steps 150` (`24_r6v4_and_earlystop_scoreboard.md`, `25_r6v4_warmup_and_m2_edgesoff.md`)
- Diagnosed why `R6-v1..v3` failed (`0.00%`): random `Conv1d`/projections in `HegelKVExecutor` severed the orthogonal `W_ent -> M -> W_addr` bridge. Built `hegelkv/r6_kvbind_hier.py` (`KVBindHierEngine`: causal W16 token binding + exact FP32 chunk WY 2-shell associative memory + neutral page salience -> `HegelKVExecutor.forward_preencoded`, zero private bytes, zero `remapkv` imports, Tier-L `PASS_P0_ZERO`, `10/10` CUDA tests).
- Adding `--route-warmup-steps 150` (150 steps of aux-only warmup before joint routing) **eliminated the `s3` cold-start basin (`3/3` convergence across all hierarchical arms)** and **rescued `m4_hegel` from `0.00%` to `90.62%` (4K) / `81.25%` (16K)** with `hop16=0.000` (proving cold-start gradient poisoning, not geometric incompatibility).
- **`m2_hegel_edgesoff`** jumped from `2.60%` -> `17.71%` at 16K (`switch: 45.8% -> 79.7%`, `aux_ce=0.0006–0.0186`), isolating `m2_hegel`'s remaining gap on Qwen to unnormalized semantic binary-tree pooling (missing `normalize_interior_keys=True`).
- **Final 12/12 converged `R6-v4` checkpoints** (`route_warmup=150`, `test`, `n=64` pairs):
  - `b1_symtree` (`3/3`): 4K `100.00±0.00%`, 16K `98.96±0.74%`, `j_rt = 16` (**15.4× narrower**)
  - `m4_vanilla` (Poincaré, `3/3`): 4K `99.48±0.74%`, 16K `95.83±3.21%`, `j_rt = 20` (**12.3× narrower**)
  - `m4_hegel` (`3/3`): 4K `97.40±2.66%`, 16K `91.15±5.75%`, `j_rt = 28` (**8.8× narrower**)
  - `b0_flat` (`3/3`): 4K `98.44±1.28%`, 16K `94.27±4.48%`, `j_rt = 246`

### 3. Wave-5 Breakthrough B — Shallow Early-Stop Zero-Descent (`ES_confirm`, `24_r6v4_and_earlystop_scoreboard.md`)
- Fixed `Kind.STOP` masking (`allow_public_stop=True` iff `is_public` & wholly inside single `accept_span`, never root/straddling/private) + leak-free prompt-invariant 4-slice `r1 variant=early_stop` (`--uniform-page-pool`).
- Across 6 arms × 3 seeds (`eval_pairs=256`, `test`), **`m2_hegel (sc=0.30)` is the ONLY arm to learn selective shallow zero-leaf-read stopping**:
  - `stop0` (`calm_macro`): `87.0±13.2%` (4K) / `90.9±10.4%` (16K); `stop1 = stop3 = 0.0%` (zero false private stops); `stop2` (`dense_macro`): `15.8% / 18.0%`; **`selectivity = +0.713 / +0.729`**.
  - `calm_macro` depth cut `-31% / -29%` (`5.06` vs `7.10` @ 16K); private accuracy preserved (`87.47±0.34%` vs `b0_flat 87.89%`, `b1_symtree 87.86%`).
  - `8.1×` lower 16K seed SD vs `m2_hegel_nostop` (`±2.11%` vs `±17.10%`), and `6–8×` higher `dense_macro` exception accuracy (`20.70% / 18.49%` vs `b1_symtree 3.39% / 2.41%`).
  - Honest trade-off: `calm_macro` accuracy drops from `87.4%` (`b1_symtree`) to `51.3–59.9%` on zero-leaf-read stops (`overall acc 63.31% / 61.18%`).

### 4. `202/202` External SOTA Head-to-Head on Frozen `Qwen2.5-1.5B-Instruct` (`26_external_sota_quest_public_bench.md`, Tier-L `PASS_P0_ZERO`, 8/8 CUDA tests, 0 NaN/Inf)
- **Suite A — End-to-End `R6-Evicted` & `R6-Retained` (real 4-digit Qwen generation, `test`, `n=64` pairs)**:
  - **`R6-Evicted` 4K**: `MEIS b1_symtree` **`87.50±0.00%`** paired (`92.71%` mean, `0.00%` stale, `j_rt=15.9`), `m4_vanilla` **`86.98±0.74%`** (`j_rt=19.8`), `m4_hegel` **`84.38±2.55%`** (`j_rt=27.2`), `b0_flat` `85.42%` (`j_rt=54.0`) — **matching `Oracle-Page` (`87.50%`)**, while **`Full KV`, `Quest-Flat`, `Quest-Decode`, `Quest-HierTree`, `SnapKV`, `Mean-Key` (all `K=1..8`), and `StreamingLLM` ALL score `0.00%` paired exact!**
  - **`R6-Evicted` 16K**: `b1_symtree` **`31.77±0.74%`** (`55.99%` mean, `j_rt=16.0`), `m4_vanilla` **`31.25±0.00%`** (`j_rt=20.0`), `m4_hegel` **`30.73±0.74%`** (`j_rt=28.0`) — **matching `Oracle-Page` (`31.25%`)**, vs `0.00%` for ALL static SOTA & `Full KV`! (Raw frozen 1.5B Qwen reader drops `87.5% -> 31.25%` paired at 16K RoPE distance while MEIS routing stays `90.6–97.9%`.)
  - **`R6-Retained` 4K / 16K**: `b1_symtree` **`89.06% / 36.46%`**, `m4_vanilla` **`88.54% / 33.33%`** vs `Oracle-Page` `89.06% / 32.81%`, `Full KV` `14.06% / 4.69%`, best external `Quest-Decode (K=8)` `6.25% / 0.00%`, `SnapKV (K=8)` `4.69% / 0.00%`.
- **Suite B — Public `LongMemEval-KU` (zero-training, ChatML, `75/78` @ 8K, `78/78` @ 16K, `evidence_in_local_window = 0.0`, exact 2 evidence sessions in 78/78 items)**:
  - **8K (`n=75`)**: Training-free `quest_hiertree (K=16)` leads overall (`Substr 54.67% / SubNum 61.33% / F1 0.225`, `j_rt=157.0`), beating `quest_flat (K=16)` (`60.00%`), `mean_key` (`58.67%`), `snapkv` (`58.67%`), `quest_decode` (`57.33%`), `full_kv` (`56.00%`).
  - **16K (`n=78`)**: `quest_hiertree` beats `quest_flat` at ALL `K ∈ {4,8,16}` (`SubNum 15.38 / 35.90 / 52.56%` vs `12.82 / 35.90 / 50.00%`) at `1.17–2.92×` narrower `j_rt` (`83.9 / 146.0 / 210.0` vs `245.0`). Strongest zero-training 16K baseline is **`snapkv (K=16)` (`57.69% / 65.38%`, `F1 0.237`)** vs `full_kv` (`52.56% / 60.26%`, `F1 0.237`).
  - **Known diagnostic gap**: `LatRec` / `StaleOnly` saturate at `100% / 0%` because unioning over all 96 late-layer head slots (`L20–27 × H0–11`) covers at least one page of the latest session.
- **Suite C — Public `NoLiMa` (zero-training, ChatML, `n=100`, 4K & 16K)**:
  - `oracle_page (K=1)`: **4K `21.00%` (4.2× `full_kv 5.00%`)**, **16K `12.00%` (12.0× `full_kv 1.00%`)**. Best external sparse baseline: `quest_flat` (`K=8` `10.00%` @ 4K; `K=16` `6.00%` @ 16K; `quest_hiertree K=16` `5.00%` @ `j_rt=208.6`).

### 5. NEW — `LongMemEval-KU` `v1 + v2` Causal Stale-Eviction Ceiling Diagnostic (Frozen `Qwen2.5-1.5B-Instruct`, ChatML, 0 NaN/Inf)

We measured BOTH prefill-time physical eviction of earlier stale evidence pages (`excluded_pages=earlier_remote`) AND sparse `forced_pages` with `dense_early_layers ∈ {0, 2}` and full latest session context:

| Condition | 8K `Substr` | 8K `SubNum` | 8K `F1` | 8K vs Ref (`+fix/-reg`, `joint/30`) | 16K `Substr` | 16K `SubNum` | 16K `F1` | 16K vs Ref (`+fix/-reg`, `joint/27`) |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `full_kv` (baseline) | 48.00% | 56.00% | 0.206 | — | 52.56% | 60.26% | 0.237 | — |
| `snapkv K=16` (baseline, `d=0`) | 49.33% | 58.67% | 0.209 | — | **57.69%** | **65.38%** | 0.237 | — |
| `quest_hiertree K=16` (baseline, `d=2`) | 54.67% | 61.33% | 0.225 | — | 46.15% | 52.56% | 0.210 | — |
| `oracle_evict_earlier_from_full` (`v1`) | 54.67% | **65.33%** | 0.216 | vs FK: **`+8/-1` (`+7`)**, `5/30` | 50.00% | 60.26% | 0.245 | vs FK: `+4/-4` (`0`), `1/27` |
| `snapkv_k16_evict_earlier` (`v2`, `d=0`) | 53.33% | **64.00%** | 0.216 | vs SK16: **`+5/-1` (`+4`)**, `5/30` | 51.28% | 61.54% | 0.244 | vs SK16: `+1/-4` (`-3`), `1/27` |
| `quest_hiertree_k16_evict_earlier` (`v2`, `d=2`) | 45.33% | 54.67% | 0.203 | vs QH16: `+2/-7` (`-5`), `5/30` | 38.46% | 42.31% | 0.214 | vs QH16: `+1/-9` (`-8`), `1/27` |
| `oracle_both_spans` (`v1`, `d=0`) | **58.67%** | 62.67% | **0.246** | vs FK: `+10/-5` (`+5`), `8/30` | 53.85% | 58.97% | **0.320** | vs FK: `+7/-8` (`-1`), `4/27` |
| `oracle_latest_span` (`v1`, `d=0`) | 48.00% | 57.33% | 0.226 | vs FK: `+11/-10` (`+1`), `8/30` | 37.18% | 42.31% | 0.244 | vs FK: `+3/-17` (`-14`), `2/27` |
| `oracle_latest_span_d2` (`v2`, `d=2`) | 49.33% | 57.33% | 0.238 | vs FK: `+11/-10` (`+1`), `8/30` | 37.18% | 44.87% | 0.228 | vs FK: `+4/-16` (`-12`), `3/27` |
| `oracle_latest_session_d2` (`v2`, `d=2`) | 52.00% | 60.00% | 0.242 | vs FK: `+7/-4` (`+3`), `5/30` | 53.85% | 60.26% | **0.312** | vs FK: `+6/-6` (`0`), `4/27` |

*(Avg page counts: 8K `latest_span=5.09`, `latest_session=46.33`, `earlier_span=6.71`; 16K `latest_span=4.97`, `latest_session=47.18`, `earlier_span=6.56`. Note `v1+v2` physically evicted earlier pages during **prefill**, which modifies downstream hidden states and bounding-box distributions; it did NOT test decode/routing-only suppression keeping the prefill intact!)*

**Three razor-sharp empirical discoveries from the raw `v1 + v2` failure traces**:
1. **Stale-fact interference is REAL and large at 8K**: `oracle_evict_earlier_from_full` jumps **`+9.33 pp` (`56.00% -> 65.33%`, `+8/-1`)** and `snapkv_k16_evict_earlier` jumps **`+5.33 pp` (`58.67% -> 64.00%`, `+5/-1`, fixing `5/30` joint `Full KV + SnapKV` failures)** — e.g. `852ce960` (`$350K -> $400K`), `0f05491a` (`-> 120 stars`), `ed4ddc30` (`30 -> 20 eggs`), `7401057b` (`-> 2 nights`), `b6019101` (`12 -> 5 MCU films`), `22d2cb42` (`Rhythm Central -> music shop`).
2. **Why blind hard prefill eviction hurts at 16K and on `quest_hiertree`**:
   - At 16K, `oracle_evict_earlier_from_full` stays flat (`60.26%`, `+4/-4`) and `snapkv_k16_evict_earlier` dips (`65.38% -> 61.54%`, `+1/-4`); `quest_hiertree_k16_evict_earlier` drops `-6.66 pp` (8K) / `-10.25 pp` (16K).
   - **Query-role mismatch**: Some KU questions ask about **previous or before-and-after states** (`50635ada`: *"previous United Airlines status"* -> `Premier Silver`; `031748ae`: *"before 4, now 5"*). Hard deletion erases the answer (`50635ada` flipped from right to `"I'm sorry..."`) — directly motivating MEIS's **query-conditioned 2-shell (`M_live` + `M_init`)** architecture!
   - **Context-grounding collapse**: Stripping down to ~5 marked `latest_span` pages alone collapses 16K to `42.31–44.87%` (`19/78` abstentions, even with `dense_early_layers=2`!), whereas restoring the full latest session (`47.18` avg pages) jumps **`+15.39 pp` (`44.87% -> 60.26%`, `F1 0.312`)** and `oracle_both_spans` lifts 16K `F1` from `0.237 -> 0.320`!

---

## Two Questions for Turn 5 (Please Deliver Both Concretely!)

### Question 1 — Updated Paper Mainline, Title & 4-Table / 2-Figure Blueprint
In Turn 4, `R6` was still a negative boundary (`0.00%`). Now:
- `R6` is **cracked (`98–100%` routing, `12/12` converged, matching `Oracle-Page` on real frozen `Qwen2.5-1.5B-Instruct` 4-digit generation at `8.8–15.4×` narrower `j_rt`)**, while **every static external SOTA (`Quest-Flat`, `Quest-Decode`, `Quest-HierTree`, `SnapKV`, `Mean-Key`, `K=1..8`) and `Full KV` score `0.00%` paired exact** on `R6-Evicted`.
- `MEIS_R5_two_mode.py` confirmed your exact binary modal-allocation prediction (`dH=0.0000, dF=0.0000`).
- `m2_hegel` achieved the **only** selective shallow zero-leaf-read early-stop (`selectivity=+0.729`, `0.0%` false private stops).
- Public zero-training `LongMemEval-KU` (`8K` `quest_hiertree` win `61.33%`, `16K` `snapkv K=16` strong baseline `65.38%`, `v1+v2` causal ceiling `+9.33 pp` @ 8K) and `NoLiMa` (`oracle_page K=1` = `4.2× / 12.0×` `full_kv`).

Please give us the **upgraded paper title, abstract thesis, publication-grade claims hierarchy (Tier S / A / Negative Boundaries), and exact 4-table / 2-figure manuscript blueprint** ready for `paper-writing-relay` — explicitly showing how to unify: (a) `R6` real frozen Qwen vs `Quest`/`SnapKV`/`Full KV`, (b) `R5` public-address binary modal allocation (`6× HV`), (c) `R3` Poincaré `m4_vanilla` + `R4` Euclidean geometry crossover, (d) structural learning vs physical shortcut traversal (`phys_drop`) + `m2_hegel` selective early-stop, and (e) honest public `LongMemEval-KU` / `NoLiMa` boundaries (and what Task 2 can add if positive).

### Question 2 — Task-2 Co-Design: Leak-Free Open-Domain Dynamic Routing on `LongMemEval-KU` (Grounded in Our `v1 + v2` Ceiling!)
Given our exact `v1 + v2` results (huge **`+9.33 pp` / `+5.33 pp` 8K stale-eviction headroom**, **`+0.075–0.083` 16K `token_f1` headroom**, **0% gain for destructive hard prefill eviction at 16K**, **massive `+15.39 pp` gain from keeping full session context**, and **historical/previous-state questions** needing `M_init`-like preservation):

Please rigorously critique, sharpen, and rank **≥2 concrete, 100% leak-free architectures** to test on `LongMemEval-KU` (`8K` & `16K`, frozen `Qwen2.5-1.5B-Instruct`, identical ChatML prompt & frozen `score_longmemeval_item` metrics, plus **`NoLiMa` (`n=100`) as zero-collateral negative control** for non-updating facts):
- **Candidate A (Zero-Training Causal Routing-Only Semantic Overwrite — `SnapKV` / `Quest-HierTree` + Soft Suppression Gate)**: Keep the **prefill 100% intact** (NO destructive `excluded_pages` in prefill!), detect session-level semantic overwrite pairs `(p_old, p_new)` from frozen Qwen L12/L20 contextual embeddings (or key centroids) across distinct sessions, and apply **soft, query-conditioned routing attenuation** to `p_old` (plus optional session-window expansion around `p_new` so grounding context stays intact; preserving `p_old` when the query signals historical/before-and-after intent, echoing `M_live` vs `M_init`). Evaluated **100% zero-shot**!
- **Candidate B (Zero-Shot Synthetic-NL Transfer `KVBindHier-NL`)**: Replace lexical `W_ent/W_addr` in `KVBindHierEngine` with frozen Qwen contextual turn/page representations + causal delta-overwrite 2-shell WY memory (`M_live`/`M_init`) + `b1_symtree` / `m4_vanilla`, trained **strictly on procedurally generated synthetic multi-session English update + historical-query + non-update dialogues (zero LongMemEval overlap)**, evaluated **100% zero-shot** on `LongMemEval-KU` (8K & 16K) + `NoLiMa`!
- **Candidate C (Strict 5-Fold Question-Disjoint CV Light Semantic Calibrator — Labeled Supervised Reference Only)**: Tiny (`<=50K` params) causal staleness/session-salience scorer fit across 5 question-disjoint folds of `LongMemEval-KU` solely to quantify the zero-shot vs calibrated gap.
- *(Or propose a cleaner, stronger 4th candidate — e.g., **session-grouped page selection** combined with `SnapKV` + causal semantic overwrite!)*

Also specify:
1. **Exact non-saturating retrieval diagnostic** to replace union `LatRec=100% / StaleOnly=0%` (e.g., per-head mean latest-page recall, top-K page precision, latest-minus-earlier attention/score margin, and historical-vs-current slice split).
2. **Exact go/no-go falsification thresholds** for Task 2 (including an honest stop-loss boundary if 16K frozen-1.5B generation remains bottlenecked by reader capacity rather than routing, and whether to add an optional 7B/3B reader check later vs shipping the paper now).
3. **Recommended minimal remote GPU experiment matrix** (10 GPUs idle across 4 nodes: `jtl110gpu`, `jtl110gpu2`, `jtl311linux`, `node007`, max 12 GB VRAM/GPU) so we get clean, decisive, leak-free answers fast.
