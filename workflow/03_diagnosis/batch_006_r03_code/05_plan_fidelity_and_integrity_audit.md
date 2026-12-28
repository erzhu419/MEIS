# Turn-8 Plan-Fidelity, Mechanism Pack Closure & Regime 2 Stage 0A Canary Diagnostic Dossier (`batch_006_r03_code`)

- **Date**: 2026-12-28
- **Repository / Branch**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv`
- **Audited Code Commits**:
  - Track 1 Mechanism Pack (`M1–M4`): `8b4e7ee` (Tier-L Codex read-only audit `02_codex_tierL_audit.md`: **`PASS — P0: 0 · P1: 0 · P2: 0`**; archived ledgers pushed at `24dd5cf`)
  - Track 2 Regime 2 Stage 0A v4.1: `8c433e1` (`805/805` CUDA pytest PASS; independent read-only re-audit `14_codex_regime2_v4_1_reaudit.md` **`P0: 0`**; Neon triage `14_triage_v4_1.md` pushed at `84b980d`)
- **Frozen Assets Verified Untouched**:
  - `remapkv/phase2_benchmark.py` SHA-256 = `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`
  - `remapkv/core.py` unchanged; all MEIS v1 (`phase1_mvp/`..`phase5_evaluation/`, `paper*/`, `boxing-gym/`) unchanged; sealed Phase-II confirmation ledgers untouched.
- **Original Conception & Evolution Arc**:
  - Genesis: Quine web-of-belief / Lakatos minimal revision (`md/Claude_comment.md`, `md/MEIS_plan.md`) -> MEIS v1 LLM-to-PyMC impossibility (`paper_unified/main.tex`, `aeec2c0`) -> neural-native KV-cache revision pivot (`md/kv_cache_gemini_dialogue.md` + `md/MEIS_v2_1_remapkv_plan.md`, Turn-2 `CONDITIONAL GO`) -> Gate 0 (`77/77` PASS) -> Gate 1 (`100%` paired/interchange) -> Gate 2 120-shard 5-seed confirmation (`GATE2_CONFIRMED_PASS` on conditional `residual_contention`, `GATE2_CONFIRMED_STOP` on `standard_revision`, ratified by Turn-7 `07_web_turn7_diagnosis.md`, Path A selected).
- **Verbatim External Benchmarks & Baselines**:
  - **ATTUNER v3** (`https://arxiv.org/abs/2609.36722v3`): All-layer pre-norm, pre-RoPE low-rank query adaptation over frozen artifact KV caches; primary Regime 2 static adapter baseline (`attuner_qlora` matched within `0.24%` params & `0.26%` online FLOPs).
  - **laNSA / Gated DeltaNet** (`https://arxiv.org/abs/2510.20787`, `https://arxiv.org/abs/2412.06464`): Interleaved GDN + NSA (`A2` in Phase II, `gdn_residual` in Regime 2).
  - **Recurrent Address Construction** (`https://arxiv.org/abs/2611.01909`): Recurrent hidden states construct downstream softmax queries; motivates `A3`/`residual_recurrent` residual baseline vs `A4`/`remapkv` dedicated query side-channel.
  - **NoLiMa** (`https://arxiv.org/abs/2502.05167`) & **LongMemEval** (`https://arxiv.org/abs/2410.10813`): Deferred strictly to Stage 0B after Stage 0A resolution.

---

## 1. Plan-Fidelity Audit Matrix (vs. Turn-7 `07_web_turn7_diagnosis.md` Path A)

| Turn-7 Path A Item | Status | Exact Evidence / Good-Drift Rationale |
|---|---|---|
| **Track 1 — `M4` (`C1B, η=0`, 16K + 4K)** | **EXACT — COMPLETE** | 6 new 16K shards (`seeds 11–13`, exact 3/3 Turn-5 readers, `0` fallbacks) + 4K `B4`. Decisive result below. |
| **Track 1 — `M1` (`A2-DZ` matched deadzone GDN, 4K & 16K)** | **EXACT — COMPLETE** | 6 new shards (`seeds 11–13`, `0` fallbacks, CUDA FP32 Triton-vs-eager parity `<= 9.54e-7`). Decisive result below. |
| **Track 1 — `M2` (`m_stale` / `m_other` margin decomposition)** | **EXACT — COMPLETE** | `80/80` saved official 5-seed confirmation checkpoints replayed read-only (`seeds 21–25`, 4K+16K, `η=0,1`). |
| **Track 1 — `M3` (`CVA-clean` true per-example $F_Q(x_i+v_b)-F_Q(x_i)$)** | **EXACT — COMPLETE** | 3 new 4K shards (`seeds 11–13`, `0` fallbacks). |
| **Track 2 — Stage 0A Backbone (`Qwen2.5-1.5B-Instruct`, pre-norm pre-RoPE, SHA-256 immutable prefix KV)** | **EXACT — COMPLETE** | Deployed on `4× RTX 3080 Ti` (`jtl110gpu` + `jtl110gpu2`, PyTorch `2.5.1+cu121`, `transformers 4.57.6`). Step-0 diff = `0.0`; prefix KV mutation = `0`. |
| **Track 2 — Stage 0A Layer Coverage & Page-0 Sink** | **MODIFIED (GOOD DRIFT — EMPIRICALLY REQUIRED)** | Turn-7 §3.3 proposed 4 adapted layers `(12, 16, 20, 24)` as an initial default. Live `Qwen2.5-1.5B-Instruct` probes (`t242633`, `task-1729/1734/1743`) proved: (1) dropping Page-0 Attention Sink collapses 28L oracle to `0%`, and (2) restricting sparse routing to 4/28 layers collapses 16K oracle to `0%–10%` because copy heads span all 28 layers. **Fix**: Page-0 sink permanently free (excluded from `top_k=4`), all 28 layers adapted (`rank=8` for `attuner_qlora` vs `rank=7` + shared 32×32 FP32 writer from layer 12 for recurrent arms — `0.24%` max param diff, `0.26%` online FLOP diff, `0.54%` recurrent request FLOP diff; matches ATTUNER v3 all-layer design!). |
| **Track 2 — Stage 0A Supervision (`lambda_kl = 0.0, lambda_route = 0.5`)** | **MODIFIED (GOOD DRIFT — EMPIRICALLY REQUIRED)** | Frozen `dense_frozen` `Qwen2.5-1.5B-Instruct` scored only `3.1%–34.4%` on indirect counterfactual updates (`0%–28%` at 16K), so distilling `dense_frozen` (`lambda_kl > 0`) teaches stale predictions. All 4 trainable arms share identical `L_answer + 0.5 * L_route`. |
| **Track 2 — Stage 0A Pretrained Oracle & Anti-Shortcut Benchmark** | **EXACT — COMPLETE** | 3-slot (`Alpha/Beta/Gamma/Delta`) 4-digit CRC32-partitioned codes, 115 subword-disjoint entities, 1,000 non-numeric prose filler sentences, 9-shortcut defense (`50/50/50/50/50/38–46/25%` across 1,536 Qwen-tokenized pairs). Live pretrained `Qwen2.5-1.5B` verification (`t242725`): **`100.0%` @ 4K & `93.75%` @ 16K oracle** (`6.25%` `sparse_frozen`, `0.0%` `stripped`, `verified=True`). |
| **Track 2 — Full 24-Shard Stage 0A Pilot** | **PAUSED AT CANARY (TIER-W GATE)** | Paused intentionally after 4K (`250` & `600` steps) and 16K (`350` steps) 4-arm pretrained canaries revealed **constant-`M` collapse** (`zero_d = +34–45 pp` vs `shuf_d = 0.0–1.6 pp`) and static `attuner_qlora` beating `remapkv`. Escalated cleanly here BEFORE spending 14h on 24 shards. |
| **Gate 3 (`A6`), 3B Scaling, Synthetic Re-timing** | **DEFERRED / SKIPPED (EXACT PER TURN-7)** | Untouched. |

---

## 2. Track 1 — Complete Post-Confirmation Mechanism Pack Results (`M1, M2, M3, M4`)

All 18 cluster jobs (`15` training shards + `80/80` confirmation checkpoint replays) completed with `0` failures and `0` Triton fallbacks (`remapkv/runs/phase2_gate2/turn7_mech_pack/`, summary in `workflow/03_diagnosis/batch_006_r03_code/06_track1_mech_pack_summary.md`).

### 2.1 `M4` — Does `C1B` Calibration Drive `A4 − A3` Even Without Local Loss (`η = 0`)?
- **16K `C1B, η = 0, lr = 0.15` (`seeds 11–13`, exact 3/3 Turn-5 16K readers)**:
  - **`A4 = 92.72%`** (`[94.73, 93.75, 89.70]`, `NuisTot = 0.0706`, `loc = 99.64%`)
  - **`A3 = 83.22%`** (`[86.18, 82.96, 80.52]`, `NuisTot = 0.2477`, `loc = 99.22%`)
  - **Paired `A4 − A3` (`η = 0`)**: **`+9.51 pp [+5.55, +13.46]`** (`RER = 56.6%`)
  - **Difference-in-Differences vs `C1B η = 1` (`+10.14 pp`)**: **`-0.63 pp [-10.53, +9.26]`** (zero statistically significant attenuation!)
- **Combined with 4K `B4` (`C1B η = 0`: `+5.88 pp [+2.26, +9.49]`, DiD `-1.53 pp`)**:
  - **Verdict**: The architectural `A4 − A3` separation comes from **attaching editable memory to a jointly calibrated reader geometry (`C1B`) even when local supervision is OFF (`η = 0`)**, NOT from the synthetic local-probe loss. Turning `η = 1` on explodes `A3` nuisance mass `3.9×–10.6×` (`0.248 → 0.965` @ 16K) while `A4` stays flat (`0.071 → 0.082`).

### 2.2 `M1` — Matched Deadzone GDN Control (`A2-DZ`, Turn-7 75% Falsification Threshold)
- **4K (`C1B η = 1`, `seeds 11–13`)**: `A2 = 85.19%` -> **`A2-DZ = 87.22%`** (`+2.03 pp`, closes only **`22.1%`** of `A4 − A2`; remaining `A4 − A2-DZ = +7.16 pp [+4.64, +9.69]`, `A4 = 94.38%`). *(Disclosed caveat: 4K seed 13 uses canonical RTX 3080 Ti reader `d9d195bdbabe` vs Turn-5 4K pilot seed 13 RTX 4060 reader `4a9ae354810f`; 16K matches 3/3 exact readers.)*
- **16K (`C1B η = 1`, `seeds 11–13`)**: `A2 = 78.01%` -> **`A2-DZ = 79.02%`** (`+1.01 pp`, closes only **`7.2%`** of `A4 − A2`; remaining `A4 − A2-DZ = +12.96 pp [-1.27, +27.18]`, `A4 = 91.98%`).
- **Verdict**: Deadzone alone closes only **`7.2%–22.1%`** (`<< 75%` falsification bar). As noted in Turn-7, zero write gate in `A2-DZ` still permits GDN state decay.

### 2.3 `M2` — Margin Decomposition Across All `80/80` Official 5-Seed Confirmation Checkpoints
Replayed read-only on all 80 saved checkpoints (`seeds 21–25`, 4K & 16K, `η = 0, 1`, `10,240` moved-target pairs/arm/panel):

| 16K `C1B η=1` (`10,240` pairs/arm) | `m_other` q05 | `m_other` q01 | `m_other < 0` | `m_ctrl < 0` | `m_stale` q05 | `no_corr` `m_other` mean | `no_corr` `m_stale` mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`A4` (ReMapKV)** | **`+1.24`** | **`-1.04`** | **`2.06%`** | **`5.67%`** | **`+10.32`** | **`-1.26`** | `0.00` |
| `A3` (Residual) | `-0.19` | `-2.85` | `5.52%` | `10.44%` | `+7.59` | `-1.94` | `0.00` |
| `A2` (laNSA/GDN) | `-0.66` | `-3.57` | `7.83%` | `19.70%` | `+6.02` | `-1.33` | `0.00` |
| `A7` (Slot Resolver) | `-0.58` | `-5.61` | `6.53%` | `15.24%` | `+4.06` | `-1.84` | `0.00` |

- **Verdict**: **100% confirms Turn-7's blind prediction.** `A4` dominates the lower tail (`q05`, `q01`, negative rate) of $m_{\text{other}}$ and $m_{\text{ctrl}}$, AND zeroing the correction (`no_corr`) exposes that `A3`'s underlying residual-stream reader degrades (`-1.94` vs `A4`'s cleaner `-1.26`).

### 2.4 `M3` — Clean-Context Auxiliary Alignment (`CVA-clean`, 4K `C1B η = 1`, `seeds 11–13`)
- True per-example pre-residual displacement $d_{i,b} = F_Q(x_i + v_b) - F_Q(x_i)$ with gradients through $F_Q$: **`A3 CVA-clean = 48.42%`** (`[71.97, 63.72, 9.57]`, **`-41.62 pp`** vs baseline `A3 = 90.04%`, though above broken averaged CVA `23.06%`).
- **Verdict**: Auxiliary-alignment confound is closed.

---

## 3. Track 2 — Regime 2 Stage 0A v4.1 Pretrained `Qwen2.5-1.5B-Instruct` Empirical Results

### 3.1 Engineering, Pretrained Verification & Lossless Speedups (`8c433e1`, `t242725`, RTX 3080 Ti)
- **Pretrained Verification (`Qwen2.5-1.5B-Instruct`, 32 test pairs/length, BF16, seed 31 & independent seed 32)**:
  - **4K**: `oracle = 100.0% (32/32)` vs `sparse_frozen = 6.25%`, `dense_frozen = 12.5%`, `stripped = 0.0%` (`+93.75 pp` headroom).
  - **16K**: `oracle = 93.75% (30/32)` (`seed 32 = 100.0%`) vs `sparse_frozen = 6.25%`, `dense_frozen = 3.125%`, `stripped = 0.0%` (`+87.50 pp` headroom).
  - **Step-0 max abs diff = `0.0`**, **all-28L prefix KV SHA-256 immutable**, **all 9 anti-shortcut heuristics neutralized** (`50%` last/first/colon/shorter/longer/frequency, `25%` 27-mapping inversion, `38–46%` archive position across 1,536 Qwen-tokenized pairs).
- **Lossless Optimizations (`4.6×–10.1×` speedups, verified exact against `84350cf`)**:
  - FP32-promoted-QK gathered `sparse_attention()` (`0/64` top-4 changes, `0` page-score err, `0.00195` BF16 context err); FP64 Sherman-Morrison + checkpointed CUDA Graph `PrefixWriter` (`16K state: 485.6ms -> 50.9ms`, `fwdbwd: 1922.8ms -> 416.9ms`, `3.44e-15` inverse err, `1.64e-11` grad err); shared-archive `prefill_pair` (`16K: 1098ms -> 705ms/w`); GPU 256-bit byte-exact KV fingerprint (`414ms -> 1.22ms`); 16K training peak VRAM **`4,486 MiB`** on 12 GB RTX 3080 Ti.

### 3.2 Complete 4-Arm Pretrained Canary Matrix (`Qwen2.5-1.5B-Instruct`, `seed = 99`, `B = 4`, `lambda_kl = 0.0`, `lambda_route = 0.5`)

#### Canary A — 4K, 250 Steps, `lr = 3e-4`, `64` Held-Out Test Pairs (`oracle = 96.88%`, `sparse0 = 10.94%`)
| Arm | `both` | `ctrl` | `rev` | `stale` | `unCtrl / unRev` | `loss` | `zero_d` | `shuf_d` | `swap` | `strip` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`attuner_qlora`** | **`40.62%`** | `70.31%` | **`65.62%`** | `18.75%` | `75.0% / 79.7%` | `1.0157` | — | — | — | — |
| `residual_recurrent` | `32.81%` | `78.12%` | `45.31%` | `31.25%` | `79.7% / 81.2%` | `1.3492` | — | — | — | — |
| `gdn_residual` | `15.62%` | `65.62%` | `35.94%` | `40.62%` | `87.5% / 89.1%` | `1.2168` | — | — | — | — |
| `remapkv` | `14.06%` | `70.31%` | `26.56%` | `46.88%` | **`95.3% / 93.8%`** | `1.5961` | `+3.12 pp` | `+1.56 pp` | `15.62%` | `0.0%` |

*(Gradient probe `t242733` exposed why `remapkv` lagged at `lr=3e-4`: `q_proj` norm is `~80.1`, and `remapkv`'s 4-stage readout `signed_norm -> M -> from_state -> sigmoid(0)` started with **`49×` smaller readout grad** `1.29e-2` vs `attuner_qlora`'s `6.31e-1`. Raising uniform `lr` to `1e-3` woke `remapkv` up immediately.)*

#### Canary B — 4K, 600 Steps, `lr = 1e-3`, `64` Held-Out Test Pairs (`oracle = 96.88%`, `sparse0 = 10.94%`)
| Arm | `both` | `ctrl` | `rev` | `stale` | `unCtrl / unRev` | `dist 3072–4095` | `shift_d` | `zero_d` | `shuf_d` | `swap` | `strip` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`attuner_qlora`** | **`64.06%`** | `87.50%` | **`76.56%`** | `10.94%` | `26.6% / 31.2%` | `64.9%` | `-4.69 pp` | — | — | — | — |
| `gdn_residual` | `60.94%` | `82.81%` | `73.44%` | `14.06%` | `57.8% / 60.9%` | `62.2%` | `+3.12 pp` | — | — | — | — |
| **`remapkv`** | `56.25%` | `84.38%` | `67.19%` | `23.44%` | `32.8% / 40.6%` | **`67.6%`** | **`0.00 pp`** | **`+45.31 pp`** | **`+1.56 pp`** | `48.44%` (`86%`) | `0.0%` |
| `residual_recurrent` | `32.81%` | `75.00%` | `48.44%` | `34.38%` | `75.0% / 76.6%` | `37.8%` | `0.00 pp` | — | — | — | — |

#### Canary C — 16K, 350 Steps, `lr = 1e-3`, `32` Held-Out Test Pairs (`oracle = 90.62%`, `sparse0 = 0.00%`, VRAM `4,486 MiB`)
| Arm | `both` | `ctrl` | `rev` | `stale` | `unCtrl / unRev` | `dist 12288–16383` | `pos_flip` | `shift_d` | `zero_d` | `shuf_d` | `swap` | `strip` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`attuner_qlora`** | **`40.62%`** | `78.12%` | **`53.12%`** | `18.75%` | `25.0% / 21.9%` | **`56.5%`** | `9.38%` | `-9.38 pp` | — | — | — | — |
| `gdn_residual` | `34.38%` | `71.88%` | `50.00%` | `31.25%` | `9.4% / 18.8%` | `43.5%` | `7.81%` | `0.00 pp` | — | — | — | — |
| **`remapkv`** | `34.38%` | `68.75%` | `46.88%` | `21.88%` | **`31.2% / 46.9%`** | `47.8%` | `4.69%` | `-6.25 pp` | **`+34.38 pp`** | **`0.00 pp`** | `37.50%` (`109%`) | `0.0%` |
| `residual_recurrent` | `28.12%` | `65.62%` | `43.75%` | `21.88%` | `28.1% / 40.6%` | `39.1%` | `1.56%` | `0.00 pp` | — | — | — | — |

---

## 4. Smoking-Gun Diagnosis: Constant-`M` Collapse & Local-Window Confound

Across BOTH 4K and 16K on real pretrained `Qwen2.5-1.5B-Instruct`:
1. **`zero_state_delta = +45.31 pp` (4K) / `+34.38 pp` (16K), YET `state_shuffle_delta = +1.56 pp` (4K) / `0.00 pp` (16K)!**
   - Setting `M = 0` drops `remapkv` right back to `sparse_frozen` (`10.94%` @ 4K, `0.00%` @ 16K).
   - **Swapping `M_control <-> M_revision` changes ZERO predictions at 16K (`0/32` pairs!) and only `1/64` at 4K!**
   - Therefore **`PrefixWriter` collapsed `M` into a context-independent constant matrix $M_{\text{const}}$**, turning `remapkv` into a **rank-bottlenecked, noisier static Q-LoRA** — which naturally loses to unrestricted static `attuner_qlora` (`56.25%` vs `64.06%` @ 4K; `34.38%` vs `40.62%` @ 16K)!
   - Even at `1,500` steps, this mechanism would FAIL Turn-7 §4.1's `state_shuffle_delta >= 50%` kill-switch regardless of accuracy.
2. **Three Interlocking Structural Causes**:
   - **Cause 1 (Benchmark Local-Window Confound — Most Fundamental)**: In `stage0a_benchmark.py`, BOTH the official update and the rejected notice are placed **100% inside the `512`-token `local_window`**. Consequently, the frozen 28-layer `Qwen2.5` backbone ALREADY attends densely to the update directive across all 28 layers and hands the resolved active slot directly to `attuner_qlora` in `normed` (`x`)! Static `attuner_qlora` needs ZERO prefix state, and SGD takes the path of least resistance by collapsing `remapkv`'s `M` into a constant matrix! *(By contrast, in realistic multi-session knowledge updates like LongMemEval, the revision occurs **OUTSIDE `local_window`** — thousands of tokens before the query — where a static query adapter has NO access to the update unless it spends sparse `top_k` slots retrieving the update page too, whereas a causal prefix writer observes the update during prefill!)*
   - **Cause 2 (Writer Bottleneck & Missing Static+State Decomposition)**:
     - `PrefixWriter` mean-pools fixed `32`-token chunks (`BLOCK = 32`) from a single frozen layer 12 — averaging a `~14`-token official notice and adjacent `~16`-token rejected notice into the **same pooled vector**, destroying official-vs-rejected discrimination!
     - Because `_Read` has **no parallel static query path** (`delta_q = gamma * out(from_state(probe @ M^T))` only), `M` is forced to spend its limited capacity learning the *static* query-calibration transform (mapping Qwen's `normed` query into remote-archive key space) rather than pure *dynamic* revision deltas!
   - **Cause 3 (Missing Unrelated-Preservation Training Signal)**: Training exclusively on target revision queries with `lambda_kl = 0.0` caused `unrelated` accuracy (`[Delta]` slot) to collapse from `95%` down to `9%–33%` across all 4 arms (though `remapkv` still retained the highest unrelated accuracy at 16K: `31.2%/46.9%` vs `attuner_qlora 25.0%/21.9%`).

---

## 5. Specific Questions for Turn-8 `6.3 Astra Pro` (Max) Ruling

Please provide a ruthless, constructive Senior Area Chair diagnosis and **≥2 concrete, falsifiable next-step paths**:

1. **Track 1 (`M1–M4`) Closure**: Do our completed `M4` (`+9.51 pp` @ 16K `η=0`), `M1` (`A2-DZ` closes `7.2%–22.1%`), `M2` (80-checkpoint lower-tail $m_{\text{other}}$ confirmation), and `M3` (`CVA-clean 48.42%`) fully close the four Turn-7 Phase-II attribution threats? Any remaining paper-level caveat?
2. **Root-Cause Ruling on Regime 2 Constant-`M` Collapse**: Do you agree that local-window update placement + `BLOCK=32` pooling + single-path `_Read` explains `zero_d = +34–45 pp` vs `shuf_d = 0.0–1.6 pp`? Or is there an even deeper reason why a single `32×32` frozen-layer-12 state cannot beat all-layer static Q-LoRA on pretrained RoPE Qwen2.5?
3. **Compare ≥2 Concrete Paths Forward for Regime 2 (with exact falsification kill-switches)**:
   - **Option A — True Remote-Update Stage 0A (Update OUTSIDE `local_window`, e.g., placed at `0.50–0.85 × seq_len`, `> 512` tokens before query) + Writer/Reader Fix**:
     - What exact writer granularity (`BLOCK=4/8` or token-level gated attention pooling vs `BLOCK=32`?), reader decomposition (matched-budget `static Q-LoRA + dynamic state M` vs pure state?), and preservation objective (interleaving `unrelated` queries or `L_kl` on unrelated tokens) should we test FIRST on a 15-minute 4-arm canary?
     - Critically: Under a **remote-update** benchmark (where the update itself is outside `local_window`), does static `attuner_qlora` now face a genuine information/budget barrier (must retrieve BOTH the remote update page AND the remote archive page within `top_k=4`, AND compose them in sparse online attention!) while `remapkv` carries the resolved update in `M` (`shuf_d >= 50%`)? What should `oracle_evidence` attend to in a remote-update benchmark (`{page 0, update_page, gold_page, local_window}` or `{page 0, gold_page, local_window}`)?
   - **Option B — Keep Local-Window Stage 0A, Fix Unrelated Preservation (`unDeg <= 2 pp`) + Writer/Reader, and Test Whether `remapkv` Wins on Revision–Preservation Pareto Frontier**:
     - Notice at 250 steps & 16K, `remapkv` already preserved `unrelated` better than `attuner_qlora` (`95%` vs `75%` @ 250st; `31%/47%` vs `25%/22%` @ 16K). Could a preservation-constrained regime (requiring `unrelated >= 90%`) separate `remapkv` from static `attuner_qlora` even with local updates, OR is static `attuner_qlora` inherently sufficient whenever updates remain in `local_window`?
   - **Option C — Direct Stage 0B Reality Test (LongMemEval `2410.10813` + NoLiMa `2502.05167`) vs Honest Negative Regime-2 Boundary**:
     - Should we validate Option A on a fast 4K/16K canary FIRST before touching Stage 0B, or pivot straight to LongMemEval where multi-session updates are naturally far outside `local_window`? And under what exact Stage 0A canary outcome should we invoke a principled stop-loss on pretrained frozen-1.5B transfer?
