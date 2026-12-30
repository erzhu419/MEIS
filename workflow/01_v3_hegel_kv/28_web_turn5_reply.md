22_master_final_scoreboard.md文档24_r6v4_and_earlystop_scoreboard.md文档25_r6v4_warmup_and_m2_edgesoff.md文档26_external_sota_quest_public_bench.md文档

| branch: meis-v3-hegel-kv | commit: 082c148faa6a7dd83a2687fb13ea78bdfd22ef05 | verified: ]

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

We measured BOTH prefill-time physical eviction of earlier stale evidence pages (`excluded_pages=earlier_rem

# Turn 5 ruling — Promote R6 to the paper’s main result

**Proceed with manuscript preparation immediately. Run Task 2 in parallel, with Candidate D as the highest-priority experiment.**

The scientific contribution has evolved considerably since Turn 4. MEIS now demonstrates a separation between three operations that are frequently conflated in KV-cache research:

- **Remembering** which information remains valid after an update.
- **Searching** for the evidence under a constrained routing width.
- **Reading** that evidence successfully with a frozen language model.

Your results show that these operations can succeed or fail independently. That is a stronger organizing principle for the paper than universal superiority of any individual hierarchical architecture.

I inspected the implementation at 082c148, checked all four scoreboards, verified the frozen-boundary comparison against 6b63f81, and independently reanalyzed the four committed LongMemEval oracle prediction files.

## Deliverables

| File | Contents |
| --- | --- |
| MEIS_T5_Relay.md | Complete manuscript handoff, abstract, populated tables, architectural specifications, falsification thresholds and implementation instructions |
| MEIS_T5_Figures.zip | Two manuscript figures in editable SVG and high-resolution PNG, with Python rendering source |
| MEIS_T5_matrix.json | Machine-readable 10-GPU experimental design, exact arms, item sharding, controls and decision thresholds |
| MEIS_T5_recheck.py | CPU-only paired KU reanalysis and optional R6 reader-parity audit |

---

# Question 1 — Updated publication mainline

## 1.1 Recommended title

> **What Must a KV Router Remember? Separating Update State, Search Width, and Answer Quality**

I would retain **MEIS** as the framework name and introduce the Hegelian Wormhole-Tree as the architectural design space within the method section.

This positioning gives the strongest results room to stand independently of whether lateral wormholes ultimately become the best-performing component.

## 1.2 Abstract thesis

> A memory system answering questions about changing facts must preserve updates, locate relevant evidence and enable a reader to use that evidence. We separate these operations through a supervised associative writer, hierarchical page selection and a frozen Qwen2.5-1.5B-Instruct reader. On 64 held-out pairs of controlled binding problems, a four-way hierarchy achieves 100% and 97.92% paired page selection at 4K and 16K, reducing peak routing width from 246 to 16 candidates at 16K. With the update retained, paired generation reaches 89.06% and 36.46%, compared with 14.06% and 4.69% for full-cache attention. Separate experiments reveal that two allocation modes recover the measured multi-objective hypervolume, logical dependency interventions can coexist with harmful physical traversal, and selective early stopping trades evidence access against answer quality. Public long-memory experiments further demonstrate that earlier evidence can remain essential even in knowledge-update tasks.

The full abstract and corresponding implementation references are in the relay document.

## 1.3 Tier S — R6 establishes the central contribution

**Lead with R6-Retained. Use R6-Evicted as the complementary information-preservation experiment.**

| System | Paired route 16K | Retained generation 4K / 16K | Evicted generation 4K / 16K | 16K routing width |
| --- | --- | --- | --- | --- |
| **MEIS B1** | **97.92%** | **89.06 / 36.46%** | **87.50 / 31.77%** | **16** |
| MEIS M4 Vanilla | 96.88% | 88.54 / 33.33% | 86.98 / 31.25% | 20 |
| MEIS M4 Hegel | 90.62% | 85.94 / 33.33% | 84.38 / 30.73% | 28 |
| MEIS Flat | 94.27% | 86.98 / 32.29% | 85.42 / 30.21% | 246 |
| Oracle-Page | Supplied | 89.06 / 32.81% | 87.50 / 31.25% | — |
| Full KV | — | 14.06 / 4.69% | 0 / 0% | — |
| Quest-Decode K=8 | — | 6.25 / 0% | 0 / 0% | — |
| SnapKV K=8 | — | 4.69 / 0% | 0 / 0% | — |

The Retained result is exceptionally useful because the original directive remains available to competing readers.

B1 gains **75.00 pp at 4K and 31.77 pp at 16K** over Full KV while using one selected remote page.

### Why Evicted requires a different interpretation

I verified the [R6 dataset construction](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/datasets.py#L153-L178) and [generation loop](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/run_sota_eval.py#L154-L178).

The Evicted comparison readers receive identical surviving prefixes and questions across the two worlds. MEIS has previously processed the distinguishing public notice.

For two different targets $y_0\ne y_1$, a deterministic reader receiving identical input $x$ necessarily satisfies

$$
\mathbf 1[f(x)=y_0]\mathbf 1[f(x)=y_1]=0.
$$

Consequently, the external baselines' zero paired accuracy is mathematically inevitable under that information restriction.

**Turn this into a formal proposition in the paper.** It establishes the necessity of preserving distinguishing update state. The Retained experiment then demonstrates the empirical effectiveness of your implementation.

I would add one simple state-matched comparator, a deterministic public entity-to-current-address dictionary with the same redacted writer visibility and one-page frozen reader. That will sharply distinguish the contribution of learned binding from structured address bookkeeping.

### One important pre-submission consistency check

There is a measurable reader-parity discrepancy.

For identical deterministic readers, whenever MEIS selects both correct pages its paired generation must agree with Oracle-Page. Therefore,

$$
|G_{\mathrm{MEIS}}-G_{\mathrm{Oracle}}|
\leq 1-R_{\mathrm{MEIS}}.
$$

For B1 Retained 16K:

- Observed generation difference = **3.65 pp**.
- Maximum difference attributable to routing errors = **2.08 pp**.

At least three of the 192 fit–pair outcomes require an additional explanation.

The heterogeneous GPU backends are a plausible cause. The implementation uses [different causal prefill paths on Ampere and SM75](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/sparse_qwen.py#L176-L215).

Run the supplied parity checker against the archived JSONLs, then replay the mismatched cases on the same reader instance, device, prefix and forced pages. Until that closes, describe Oracle-Page as a measured reference.

Also keep the standalone **98.96%** checkpoint result separate from the generation suite's **97.92%**. The two evaluation streams use different seed conventions.

## 1.4 Tier A — The mechanism discoveries

### A1. R5 has established effective binary multi-goal allocation

The two-mode falsifier produced an unusually clean scientific outcome.

| 16K indexed R5 | Accuracy | HV | Floor |
| --- | --- | --- | --- |
| B0 Flat | 68.10% | .0430 | .043 |
| B1 | 67.94% | .0417 | .042 |
| M5 Vanilla | 13.50% | .0000 | .000 |
| M5 Full Invalidation | 67.84% | .1953 | .195 |
| M5 No Sharing | 55.46% | .2188 | .219 |
| **M5 Hegel** | **70.21%** | **.2565** | .257 |
| M6 Unified | 47.27% | .1541 | **.307** |

The correct headline is:

> Two typed allocation modes recover the measured seven-preference hypervolume under a shared public index, achieving 5.97× flat hypervolume at 46.5× narrower peak routing width.

The newly completed ablations strengthen the mechanism story:

- Selective invalidation contributes **+.0612 HV**.
- Sharing contributes **+.0377 HV**.
- Two settings recover seven-setting HV and floor to displayed precision.

Preserve the unindexed reversal and the private accuracy sacrifice. Also credit M6's higher mean worst-goal floor.

### A2. R3 and R4 establish an architecture crossover

| 16K system | R3 OOD | R4 TEST |
| --- | --- | --- |
| Flat | 93.96% | 14.01% |
| Uniform tree | 72.36% | 10.47% |
| **M4 Vanilla** | **87.88%** | 15.18% |
| M4 Hegel | 76.91% | 10.96% |
| M4 Euclidean | 73.19%* | **19.90%** |

*R3 Euclidean remains a three-seed result.*

The strongest R3 hierarchical result survived the extension. M4 Vanilla leads B1 by **15.52 pp** while using a routing peak of 20.

The updated R4 conclusion is more nuanced. Using the original three-seed means and pooled five-seed means, I reconstructed the approximate performance differences on the two added seeds.

| 16K comparison | Original three | Added two | Pooled five |
| --- | --- | --- | --- |
| R3 M4V − B1 | +12.57 | +19.95 | +15.52 |
| R4 Euclidean − Flat | +9.85 | −0.05 | +5.89 |
| R4 Euclidean − Curved | +11.02 | +5.82 | +8.94 |

The matched geometry contrast is the stronger R4 finding. Universal Euclidean superiority over flat did not replicate independently.

### A3. Physical traversal and structural learning remain separate

The five-seed results supersede my earlier three-seed interpretation.

- M2 trails edges-off by **3.40 pp**, with identical mean CC of .591.
- M2 leads no-delta by 9.60 pp and shuffled-gauge by 5.56 pp.
- Suppressing M2's first physical edge improves mean accuracy by 1.80 pp.
- M6's physical drop changes sign to +0.21 pp, and its five-seed accuracy falls to 63.98±24.04%.

Retain the logical intervention results. Remove any assertion that wormholes consistently improve inference.

This is an empirical dissociation between logical dependency behavior and the value of actual physical shortcuts.

### A4. Early stopping demonstrates adaptive resolution

This result deserves a main-text panel.

| 16K | M2 No-Stop | M2 Hegel STOP |
| --- | --- | --- |
| Calm stopping | 0% | **90.9%** |
| Private stopping | 0% | **0%** |
| Calm depth | 7.21 | **5.06** |
| Private accuracy | 83.82% | **87.47%** |
| Overall accuracy | 61.39% | 61.18% |
| Token reads | 144.0 | 139.6 |
| Node visits | 100.1 | 101.7 |

The matched calm-depth reduction is **29.8%**. Total token reads decline by **3.06%**.

I verified that public/span eligibility is used for training supervision. The stop-enabled configuration also introduces a sketch bonus for STOP candidates.

Frame this as learned selective resolution with an accuracy–work tradeoff. It is premature to describe it as an established inference speedup.

## 1.5 Exact four-table and two-figure blueprint

| Placement | Contents | Scientific purpose |
| --- | --- | --- |
| **Table 1** | R6 Retained and Evicted, all MEIS arms, Oracle, Full KV and external comparators | Update preservation and generation |
| **Table 2** | R3 OOD and R4 TEST geometry panels | Architecture crossover and width |
| **Table 3A** | M2 retraining ablations, IC and physical interventions | Structural versus traversal effects |
| **Table 3B** | R5 indexed allocation, no-share, full-invalidation, two-mode test | Budget allocation |
| **Table 3C** | ES matched controls | Selective resolution |
| **Table 4** | KU and NoLiMa, oracle interventions, eventual Task 2 results | External validity |

**Figure 1** illustrates the writer–reader information paths and the R6 routing-generation separation.

**Figure 2** presents the geometry crossover, R5 two-setting result, early-stop tradeoff and KU paired interventions.

Both figures have been rendered and visually checked. Editable sources are included in the figure package.

Keep R1, R2 and the unstable M6 extension in the boundary discussion.

For public benchmarking, one factual correction matters. Quest-HierTree versus Quest-Flat at 16K achieves **+2, 0 and +2 correct answers** at K=4,8,16. K=8 is tied. Its work metric is mean evaluated nodes per head-query, which differs from MEIS's peak routing-width metric.

---

# Question 2 — Task 2 open-domain routing

## 2.1 New discovery from your committed prediction traces

I independently joined and re-scored the four lme_oracle_ceiling JSONs by question ID.

**The strongest opportunity is preserving useful prior evidence and recovering context at the first answer token.**

| Paired intervention | n | Fix / regression | ΔSubNum | ΔF1 |
| --- | --- | --- | --- | --- |
| 8K latest span → latest session, d=2 | 75 | +6/−4 | +2.67 pp | +.0035 |
| 16K latest span → latest session, d=2 | 78 | **+15/−3** | **+15.38 pp** | **+.0841** |
| 16K latest span → both spans, d=0 | 78 | **+15/−2** | **+16.67 pp** | **+.0755** |
| 16K latest span → both spans, union ≤16 pages | 70 | **+14/−2** | **+17.14 pp** | **+.0801** |

The third comparison has exploratory paired exact $p=.00235$. The fourth has $p=.00418$.

Two additional findings materially change the optimal design.

### Finding 1 — Dual-version evidence is affordable

At 16K:

- The latest session requires **27–76 pages**.
- Every full-session oracle exceeds K=16.
- The median union of both marked evidence spans is only **four pages**.
- **70/78 questions** fit both marked spans within K=16.

That makes dual-version retrieval substantially more attractive than attempting to recover whole sessions.

These oracle comparisons still use unequal page counts, so the next experiment must equalize K.

### Finding 2 — The first generated token is critical

Among the 16K fixes:

- **12/15** session-restoration fixes changed the first generated token.
- **14/15** both-span fixes changed the first generated token.
- **13/14** budget-feasible both-span fixes changed the first generated token.

This reveals a fundamental limitation in Candidate A as originally proposed.

Your [SnapKV implementation](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/sparse_qwen.py#L349-L379) performs dense question processing before installing static sparse pages for subsequent decoding.

A strictly post-question routing modification **cannot change the first generated token**.

That is why I recommend introducing Candidate D.

## 2.2 Architecture ranking

| Rank | Candidate | Training | Primary purpose |
| --- | --- | --- | --- |
| **1** | **D — Two-version context bundles with final-prompt replay** | None | Highest immediate breakthrough potential |
| **2** | A — Strict decode-only soft suppression | None | Clean causal isolation |
| **3** | B — Synthetic-language KVBindHier | Synthetic only | Highest longer-term architectural upside |
| **4** | C — Five-fold semantic calibrator | Supervised | Quantify remaining calibration gap |

## 2.3 Candidate D — My recommended flagship

### Two-version context bundles

Construct a chronological public index from frozen Qwen L12 and L20 representations.

Each completed assertion contributes

$$
z_i=(k_i,v_i,t_i,s_i,P_i)
$$

where the fields represent semantic slot, asserted value, timestamp, session and physical page support.

The key innovation is to separate **slot identity** from **value identity**.

Two sentences about different MCU film counts should have similar slot representations and conflicting value representations. Two related statements about different attributes should remain compatible.

### Step 1 — Detect semantic revision pairs

Use frozen contextual pooling combined with public lexical structure.

$$
s_{ij}=0.55C(i,j)+0.45J(i,j)
$$

where $C$ is averaged contextual cosine similarity rescaled to $[0,1]$, and $J$ is IDF-weighted Jaccard similarity over slot terms after masking candidate values.

Require:

- Different chronologically ordered sessions.
- Consistent referent and attribute.
- Compatible value types.
- A genuine replacement signal before attenuation.

Simple semantic similarity alone cannot distinguish updates from complementary information.

The relay specifies concrete initial thresholds, ambiguity handling and activation rules.

### Step 2 — Query-conditioned temporal roles

| Query role | Retrieval policy |
| --- | --- |
| Current | Prefer latest evidence, preserve a prior witness |
| Original | Prefer initial evidence |
| Previous | Prefer the immediate predecessor |
| Before-and-after | Preserve both versions |
| Ambiguous | Symmetric support, no suppression |

**Important refinement:** M_init is insufficient for previous-state queries after three or more updates. Preserve a predecessor pointer alongside M_live and M_init.

### Step 3 — Exact K=16 allocation

For every active layer-head:

| Allocation | Pages |
| --- | --- |
| Native head-specific evidence ranking | 10 |
| Earlier and later version witnesses | 2 |
| Contextual neighboring pages | 4 |
| **Total** | **16** |

Assign neighboring pages 3:1 toward the requested version, or 2:2 for comparative and uncertain queries.

Deduplicate physical pages before charging and backfill unused slots from the original native ranking.

When no semantic update pair passes the gate, preserve the baseline selection exactly.

### Step 4 — Final-prompt-token replay

This is the most important engineering upgrade.

1. Preserve the entire original history prefill.
2. Run the unchanged dense SnapKV question pass.
3. Compute the new page allocation.
4. Remove only the last question-token KV row from a fresh copy of the online cache.
5. Replay that token at its original absolute position using the sparse selected pages.
6. Generate the first answer token and continue greedy decoding normally.

This preserves history representations while allowing semantic routing to influence the first answer token.

Use four matched replay variants.

| Arm | Intervention |
| --- | --- |
| R0 | Original sparse pages, final-token replay |
| RC | Symmetric contextual bundles |
| **RD** | Temporal two-version bundles |
| RX | Identical bundles with reversed temporal assignments |

The contrasts provide unusually clean attribution.

- RD − R0 measures the incremental allocation benefit.
- RD − RC measures temporal orientation.
- RD − RX tests whether chronological direction matters.
- R0 − SnapKV measures the benefit of replay timing itself.

If RC matches RD, you discover a context-grounding mechanism. If RD wins decisively, you have evidence for open-domain temporal routing.

Both outcomes are scientifically useful.

## 2.4 Candidate A — Keep as the strict causal control

For original per-head SnapKV importance $I_{\ell hp}$, use

$$
b'_{\ell hp}
=
\log(I_{\ell hp}+\epsilon)
-
(\log4)\,g(q,i,j)w_{\mathrm{old},p}.
$$

The maximum penalty reduces importance fourfold.

Here $g$ is the public semantic replacement confidence, and $w_{\mathrm{old},p}$ measures support for the predicted older assertion.

Apply before top-K selection. Preserve the prompt pass, protect mixed evidence pages and prohibit suppression for historical, comparative or uncertain queries.

Candidate A should be the first implemented control. Its strict intervention makes it particularly valuable for determining whether the 8K prefill-eviction gains transfer to selection alone.

## 2.5 Candidate B — Synthetic-language KVBindHier

The core associative update remains attractive:

$$
M_t=M_{t-1}
+a_t(v_t-M_{t-1}k_t)k_t^\top.
$$

Upgrade the state to represent current, initial and predecessor addresses.

My recommended first implementation uses:

- Frozen contextual turn features.
- A 64-dimensional semantic key space.
- Explicit predecessor links.
- B1 normalized hierarchical search.
- 8,192 generated training episodes and 1,024 independent synthetic validation episodes.
- Zero to four updates per slot.
- Current, previous, initial, comparative and non-updating questions.
- 150 auxiliary-only steps followed by 650 joint-training steps.

Include hard negatives involving reaffirmations, quotations, changed units, similarly named entities and different attributes of the same entity.

For multi-version questions, supervise coverage of both evidence roles. A single averaged query vector can discard the very distinction the architecture is supposed to preserve.

Start B1 first. Add M4 Vanilla after synthetic validation. Train and select entirely on procedural data, with no LongMemEval answer traces or test templates entering the generator.

## 2.6 Candidate C — Supervised reference

A 32 → 64 → 32 → 3 MLP uses only **4,291 parameters**.

Use public contextual and lexical features to classify temporal relevance.

Construct five grouped folds connecting repeated questions, both lengths and shared evidence conversations. Fit feature transforms and calibration within training folds.

Keep its results explicitly labeled as supervised out-of-fold performance. It provides a useful estimate of how much improvement might remain available through better calibration.

---

## 2.7 Leakage boundary requiring explicit handling

I inspected the [LongMemEval packer](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/datasets.py#L204-L263).

It uses answer_session_ids and has_answer to preserve both evidence sessions and allocate the remaining distractor budget. Those are upstream evaluation annotations. [GitHub](https://github.com/xiaowu0162/LongMemEval?utm_source=chatgpt.com)

You can establish **annotation-blind inference on evidence-preserving packs** while retaining completely identical prompts.

For that claim:

- The policy receives only rendered public text, chronological boundaries, frozen representations and budgets.
- It never receives answer IDs, marked spans, gold values, question IDs or packing provenance.
- The temporal classifier reads the actual question separately from the wrapper, which always requests the latest information.
- Permuting evaluator annotations after packing must leave every routing decision unchanged.
- Prefix KV, eligibility, positions and bounding boxes must remain identical across interventions.

For a stronger later confirmation, construct a second chronological pack without using evidence annotations and report coverage afterward.

Because the present examples informed the architecture, describe A/D as training-free and B as synthetic-only transfer. A completely prospective public generalization claim will require an untouched cohort.

## 2.8 Replace saturated retrieval metrics

The existing public evaluator unions across layers, heads and time. Replace this as the primary diagnostic with per-item averages.

For each of the 96 late layer-head combinations, record the selected remote slate $P_u$, latest evidence $E_N$ and earlier evidence $E_O$.

### Required metrics

$$
\operatorname{Recall}(E)
=
\frac1{96}\sum_u
\frac{|P_u\cap E|}{|E|}
$$

$$
\operatorname{Precision}(E)
=
\frac1{96}\sum_u
\frac{|P_u\cap E|}{|P_u|}
$$

$$
\operatorname{DualCoverage}
=
\frac1{96}\sum_u
\mathbf1[P_u\cap E_N\ne\varnothing]
\mathbf1[P_u\cap E_O\ne\varnothing].
$$

Most importantly, instrument the [actual FP32 attention distribution](https://github.com/erzhu419/MEIS/blob/082c148faa6a7dd83a2687fb13ea78bdfd22ef05/hegelkv/sota_bench/sparse_qwen.py#L271-L285).

$$
\Delta_{\mathrm{current}}
=
\frac1{96}\sum_u
\left[m_u(E_N)-m_u(E_O)\right].
$$

Reverse the sign for previous-state queries. For comparative queries, measure the minimum mass assigned to the two versions.

Record separately:

- Final prompt-token attention.
- First generated-token input attention.
- Gate activation and changed-slate rates.
- Answer length, abstention and token recall.
- Historical versus current correctness.

Aggregate at question level. The 96 heads are dependent measurements.

---

## 2.9 Exact proposed go/no-go thresholds

Freeze these thresholds before inspecting Task 2 results.

| Gate | Requirement |
| --- | --- |
| **16K primary accuracy** | RD ≥4 net fixes over matched SnapKV. Against the archived baseline, ≥55/78 = **70.51%** |
| **8K replication** | RD ≥4 net fixes over SnapKV and ≥1 over Quest-HierTree. Archived target ≥48/75 = **64.00%** |
| F1 preservation | ΔF1 ≥−.010 at both lengths |
| Temporal attribution | RD ≥2 net correct over each of R0, RC and RX at 16K, with ≥.020 current-role attention-margin improvement over R0 |
| Historical protection | No net loss on historical/comparative questions combined |
| Alternative quality breakthrough | 16K ΔF1 ≥.030 with positive paired bootstrap lower bound and no SubNum loss |
| NoLiMa zero observed collateral | Zero previously correct baseline items lost at either length |
| Invariance | Zero annotation-dependent selections, prefill mutations or budget violations |

These are engineering decision thresholds. Report exact paired McNemar tests and 10,000 question-level bootstrap replicates separately. Four net fixes alone may remain statistically inconclusive.

### Reader stop-loss

If the matched K=16 oracle improves evidence coverage substantially, yet both the oracle and RD achieve ≤1 net additional correct answer and <.015 F1 improvement, stop tuning the router on these labels.

A frozen **3B reader** becomes the most informative follow-up. Replay identical physical evidence selections under both readers.

A 7B check is optional. Its BF16 weights exceed a 12 GB card's capacity before KV and activation overhead, so it needs a separately labeled hardware or quantization protocol.

**Do not delay the current manuscript for either reader experiment.**

---

## 2.10 Minimal 10-GPU execution plan

Use one process per GPU, paired methods on the same physical device, and shared history prefill within each item.

| GPU lanes | Assignment | Work |
| --- | --- | --- |
| 0–3 | jtl110gpu / jtl110gpu2 | Four KU item shards, both lengths |
| 4–7 | jtl311linux / node007 | Four NoLiMa item shards, both lengths |
| 8 | Remaining compatible GPU | R6 reader-parity replay |
| 9 | Remaining compatible GPU | Invariance tests and deterministic state-matched comparator |

### First-pass matrix

| Benchmark | Arms | Lengths | Cells |
| --- | --- | --- | --- |
| KU | S, A, D, R0, RC, RD | 8K / 16K | 12 |
| NoLiMa | S, A, D, R0, RD | 4K / 16K | 10 |
| **Total** |  |  | **22** |

This requires at most **1,918 item-arm generations**.

### Attribution extension

Add the following six KU arms at both lengths:

- RX — reversed temporal assignment.
- Q — stock Quest-HierTree.
- QD — temporal bundles among reachable tree leaves.
- Oold — annotated earlier-page suppression after prompt processing.
- Onear — annotated anchors with neighboring context, exactly K=16.
- Orand — identical anchors with random budget-matched context.

The complete locked design comprises **34 cells, 353 shared item prefixes and at most 2,836 generations**.

The existing v2 diagnostic consumed approximately 308 and 429 seconds for its four-condition 8K and 16K sweeps. The proposed sharding is practical for the available hardware, although actual timing must account for replay and feature extraction.

The JSON manifest defines the exact shards and controls. It is an implementation-ready design specification. No remote jobs were submitted from this review.

---

## Final strategic decision

**The paper is ready to enter writing.**

The strongest Task 2 opportunity is now a two-version, query-conditioned memory controller that determines when earlier evidence should be suppressed, preserved or actively retrieved.

Your own committed results already show why this matters. At 16K, adding earlier evidence to the latest span recovered **15 answers while losing only two**, and the median combined evidence requirement was just four pages.

That is the architectural connection between R6's successful update binding and a genuinely useful open-domain memory system.

If Candidate D succeeds under the matched budget and negative controls, it becomes the flagship external-validity result. If it fails, the current R6, R5, geometry and intervention results still support a coherent paper, with a sharply defined explanation of where open-domain transfer remains difficult.

MEIS_T5_Relay.mdMEIS_T5_Figures.zipMEIS_T5_matrix.jsonMEIS_T5_recheck.py

ChatGPT 可能会出错。请核查重要信息。
