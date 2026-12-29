# MEIS v3 (`meis-v3-hegel-kv`) — Milestone-1 Wave-2 Diagnosis & Solution Request

- **Repository**: `https://github.com/erzhu419/MEIS`
- **Branch**: `meis-v3-hegel-kv` (branched cleanly from `meis-v2-concentric-kv @ a16b4ea`; `remapkv/` and `hegelkv/interface.py` remain **100% frozen**, 0 diff).
- **Wave-2 Code SHA**: `e2ff6cc` (Tier-L Audit 2 `PASS_P0_ZERO` + 1-line `m2_vanilla.py:167` CUDA bool `argsort` fix).
- **Canonical Web Thread**: REUSE `meis-v3-hegel-kv-gpt` (`6.3 Astra Pro` max).
- **Companion Attachment**: `12_wave2_5x2_scoreboard.md` (full 84/84 empirical scoreboard + per-seed raw table).

---

## 1. Wave-2 Executive Summary (84 / 84 Completed, 0 Missing)

Protocol: `400 steps`, `batch_pairs=4`, `lr=3e-4`, `train_len=4096`, `eval_lens=[4096, 16384]`, `eval_pairs=128`, `diag_prefix_pairs=64`, `interchange_pairs=16`, `width=64`, `state_dim=32`, `page=16`, `amp=auto` (`bf16`), seeds `101, 102`. Random chance on 256-class private targets is `0.39%`; 64-class public values is `1.56%`.

### Headline Findings
1. **Width reduction works massively (6×–64× smaller `joint_route`)**:
   - `b0_flat`: `joint_route = 768–1023` (`max_width_env = 768–1023`) on `r1, r3, r4, r5`.
   - All hierarchical arms (`b1`, `m1..m4`, `m6`): `joint_route = 7–28` (`max_width_env = 128`).
   - Exception: `m5_hegel` hit `joint_route = 180` on `r5` (and `m6_unified` hit `252` on `r5`) vs `m5_vanilla = 21`.
2. **ALL arms — including full-page `b0_flat` — stalled near marginal priors**:
   - `b0_flat` (4K / 16K): `r3 = 13.57% / 14.65%`, `r5 = 0.98% / 1.27%`, `r2 = 1.54% / 1.62%`, `r1 = 1.32% / 0.88%`, `r4 = 1.37% / 1.17%`.
   - On `r5`, **Goal 0 accuracy is `0.00%`** and **`pareto_hypervolume_3d = 0.000000`**, **`worst_goal_floor = 0.0000`** across **all 14 runs**.
3. **Real Hegel-2D mechanism signals ALREADY peek through despite severe undertraining**:
   - `r3` **M4**: `m4_hegel` (`15.10% / 14.40%`) beats `m4_hegel_eucl` by **`+0.65pp / +0.76pp`** (`14.45% / 13.64%`), and actively traverses wormhole edges (`hop = 5.134 / 5.810` vs `m4_vanilla = 0.008 / 0.004`, `eucl = 0.028 / 0.025`).
   - `r3` **M2**: `m2_hegel` (`14.08% / 14.49%`) beats `edgesoff` (`+0.31 / +0.15pp`), `shufflegauge` (`+0.05 / +0.23pp`), and `nodelta` (`+0.11 / +0.31pp`), with active `edges_revised = 18.5 / revoked = 8.3` and `delta_transport_norm = 10.011`.
   - `r2` **M1**: `m1_hegel` (`1.62% / 1.72%`) is the top arm on `r2` (`Δ_hegel = +0.20 / +0.29pp`, beating `b0_flat` `1.54% / 1.62%`).
   - `r4` **M2**: `m2_hegel` 16K-ZS (`1.50%`) beats `m2_vanilla` (`0.78%`, **`+0.72pp`**), but `trunc_rate` explodes (`24.178 / 33.610` on `m2_hegel`, `20.771 / 33.255` on `m6_unified`).
   - `r3` **M6**: `m6_unified` hits `15.23% / 14.89%` (top on `r3`, `+0.13 / +0.15pp` over best single arm), while trailing on `r1/r2/r4/r5`.
   - **Negative/flat**: `ic_edge` redirect is `0.000` on almost every run (`0.016` on `r1 m2_hegel/m6`), `causal_contrast` on `r3` is negative (`-0.014` to `-0.192`), and `r5` `m5_hegel` (`1.20% / 1.17%`) trails `m5_vanilla` (`1.56% / 1.37%`).
4. **Runtime bottleneck**:
   - `b0_flat, b1, m2, m4, m5_vanilla`: `35–160s / run`.
   - `m3_vanilla, m1_vanilla`: `564–606s`; `m3_hegel, m1_hegel`: `1182–1877s`; `m6_unified`: `1732–3275s` (20–70× slower than `b0_flat`).

---

## 2. Controlled 60-Second CUDA Diagnostic Probe (`b0_flat`, `lr=3e-3`, `L=512`, `300 steps`)

To separate optimization underfitting (`lr=3e-4, 400st`) from executor/task structural blind spots, we ran `b0_flat` at **10× higher LR** (`3e-3`) and **8× shorter length** (`L=512`, `batch_pairs=4`, `width=64`, `state_dim=32`, `page=16`, FP32) on a local RTX 4060:

| Regime | Time | Loss `[0, 99, 299]` | Overall `acc` | `pub` | `priv` | `slot` | `pg_hit` | `rlse` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `r1` | 12.9s | `[6.832, 5.959, 5.820]` | `0.0000` | `0.0000` | **`0.0000`** | `0.0000` | **`34.38%`** | `1.446` |
| `r2` | 12.6s | `[6.198, 4.947, 4.897]` | `0.0500` | `0.0556` | **`0.0000`** | `0.0625` | **`62.50%`** | `0.684` |
| `r3` | 13.3s | `[5.897, 2.973, 2.446]` | `0.1589` | `0.1589` | `N/A` | `0.1589` | `N/A` | **`0.000`** |
| `r4` | 11.8s | `[6.607, 6.087, 6.034]` | `0.0000` | `0.0000` | **`0.0000`** | `0.0052` | **`3.12%`** | `2.740` |
| `r5` | 12.8s | `[6.775, 5.756, 5.442]` | `0.0312` | `0.0469` | **`0.0000`** | `0.0182` | **`48.44%`** | `1.191` |

This single probe proves the issue is **NOT** merely insufficient training steps — even when `b0_flat` retrieves the exact right gold page (`62.5%` on `r2`, `48.4%` on `r5`, `34.4%` on `r1`), **private 4-byte copy accuracy stays `0.0000`**.

---

## 3. Six Forensic Root Causes (`RC-1` through `RC-6`)

1. **`RC-1` — Receptive-field blindness & raw page pooling (`executor.py:420, 560, 588`)**:
   - `self.conv` is a single `Conv1d(k=3)` (receptive field = 3 tokens). On `r4`, queries are 5 tokens `[QUERY_OPEN, MID, root, mid, QUERY_CLOSE]` and keys are `(root, mid, rel)` — so the query/archive address cannot even see both `root` and `QUERY_CLOSE`, explaining **`pg_hit = 3.12%`**.
   - Archive pages are pooled directly from **raw uncontextualized `neutral`** token embeddings via a static `page_pool`, destroying intra-page `(key, value)` associations.
2. **`RC-2` — Under-budgeted optimization & narrow capacity (`train_eval.py`)**:
   - `400 steps × batch_pairs=4 × lr=3e-4` with `width=64, state_dim=32` barely moves loss on 256-class targets (`r2` loss `6.19 -> 4.90`, `r3` loss plateaus at `~2.45`).
3. **`RC-3` — `_gather` private-byte copy bottleneck & slot-0 collision (`executor.py:920-922, 1020-1044`)**:
   - Attention **keys** inside `_gather` are computed via `self.reader(raw)` directly from **private byte embeddings** (`>= 256`), so random target bytes corrupt attention scores instead of letting each slot attend deterministically to `DETAIL + 1 .. DETAIL + 4` using **redacted/public** intra-page context!
   - Attention **values** are squeezed through `state_dim=32` before `self.copy: 32 -> 256`, creating an information bottleneck for 4-byte exact identity copying.
   - `logits = self.copy(remote) + pad(self.public(feature))` unconditionally adds `public` logits onto `slot 0` for **private** queries, colliding with classes `64..255` and wrecking exact 4-byte match.
4. **`RC-4` — Linear-only `self.public` readout & no public-token gather (`executor.py:430, 920`)**:
   - `self.public` is a single `Linear(32, 256)` reading only `remapped + pooled_page_summary`, with NO public-value token gather from retrieved pages. On `r1/r2/r4/r5`, factual `VALUE + v` tokens sit inside retrieved archive pages, and `b0_flat` has no mechanism to attend to them without mixing private bytes.
5. **`RC-5` — `R3` 76-token / 5-page `_edge_records` + `top_pages=1` + `rlse=0.0` (`bench_suite.py:324-398`)**:
   - Each `r3` edge block encodes 7 support/calibration `(x, SEP/CALIBRATE, y)` pairs (`~76 tokens`, spanning **~5 pages** at `page=16`), yet `cfg.top_pages=1` and `accept_spans` is `(-1, -1)` (`rlse=0.0` identically!). So the executor receives **zero routing gradient** toward `A, B, E` blocks, cannot fit both endpoints + affine map examples in `1` retrieved page, and collapses to the marginal `[-30, 30]` prior (~`15%`, loss `~2.45`).
6. **`RC-6` — Sequential Python `_write` loop bottleneck (`executor.py:515-545`)**:
   - Whenever `memory` or `trigger` is a plugin (`m1`, `m3`, `m6`), `_write` steps one event at a time in Python (`~256–1024` iterations per batch at `4K`), cloning dicts and concatenating `probes` each step, making `m1_hegel=1877s`, `m3_hegel=1182s`, `m6_unified=3275s` vs `b0_flat=45s`.

---

## 4. Stage D v2 (`meis-v2-concentric-kv`) Read-Only Status

From `remapkv/runs/regime2_stageD/s91..s95/stageD_test_s9*.json` (verified 25,920 rows across 180 panels & 2,880 docs):
- Seeds `92, 93, 94, 95` hit **`route_paired` `100.0%` (4K) / `99.22–100.0%` (16K)**, **`copy_gen_joint4` `98.83–99.22%` (4K) / `67.97–76.56%` (16K)**, and **`frozen_gen_joint4` `40.62–44.53%` (4K) / `12.50–18.75%` (16K)**.
- Seed `91` collapsed to `0.00%`, causing aggregate D1/D2/D3 gates to FAIL (45/7/15 checks).
- Note: We are preserving `remapkv/` untouched and building `hegelkv/r6_qwen_adapter.py` cleanly in v3 namespace.

---

## 5. Parallel Wave-2.5 Engineering Sprint Already In Flight (Zero Conflict)

While awaiting your Turn-2 analysis, we are dispatching 3 parallel `Codex gpt-6.3-astra @ ultra` worktrees (we will NOT merge until we review your `R3` & architecture ruling):
- **Worker A (`wt_r6_qwen_bridge`)**: Clean `hegelkv/r6_qwen_adapter.py` (`page=64, local_window=512, top_pages=1`, strict redaction & exclusions, `--model-path` + `--synthetic`).
- **Worker B (`wt_fast_exec_m1_m3`)**: Speed up `m1/m3/m5` (eliminate per-step Python overhead) + bound `m5_hegel` `last_alloc_cols` (`180` → bounded).
- **Worker C (`wt_exec_reader_upgrade`)**: Fix `RC-1, RC-3, RC-4` in `hegelkv/executor.py` + speed up `_write` checkpointing (keeping `V3_ABI` frozen, verifying `r1/r2/r4/r5` `b0_flat` 300-step probe lifts `priv` from `0%` → `30–60%+`).

---

## 6. Three Specific Questions for `6.3 Astra Pro` (Innovation-First)

Please respond strictly in **English**, verify our diagnosis against the pushed `meis-v3-hegel-kv` branch, and provide **≥2 concrete solution paths** (with recommendation) for each:

1. **Shared Executor Upgrade (`RC-1, RC-3, RC-4`)**: Are there any subtle **redaction/causality/interchange leaks** or better inductive biases in our planned fix (causal dilated conv stack + redacted `h_ctrl` page pooling; redacted-only attention keys + full-`width` raw value projection + learned public-feature `private_gate` at slot 0; 2-layer GELU `public` MLP + public-only token gather)? Should `copy` instead use a pointer-style token-ID scatter-add directly into the 256 byte classes (`scatter_add` on `raw_byte_token_id - 256`), preserving strict redaction of attention weights while giving 100% zero-shot byte generalization?
2. **Non-Cheating `R3` Redesign (`RC-5`)**: Without trivializing Wild Card A (typed 2-hop delta transport with intact local residuals, live vs copy, D/F distractors, and unseen perm×scale×rank OOD combos), how should we redesign `r3` + routing supervision so that:
   - `B0/B1` can genuinely learn the single-hop/baseline task (breaking the `15%` marginal ceiling), AND
   - **`M2_hegel` / `M4_hegel` can achieve 60–95%+ accuracy** and cleanly separate `Hegel > Vanilla > B1` and `Hegel > shufflegauge / edgesoff / nodelta` with **positive `causal_contrast`** and **nonzero `ic_edge` redirect**?
   - Specifically compare: (a) compact single-page edge blocks + `top_pages=4` + explicit `accept_spans` for `A/B/E` public support pages, (b) structured auxiliary anchor-fitting / relation-readout head fed by the gathered edge-support pages (no oracle pointers at serving time!), vs (c) a cleaner **2-phase curriculum** (Phase 1: direct single-edge/fact binding + private copy; Phase 2: full 2-hop crossed edits).
3. **Surgical Fixes for `r4`/`r5` + Optimal Overnight Wave-2.5/Wave-3 Budget (~7 hours until 08:00)**:
   - Why did `m2_hegel` on `r4` hit `trunc_rate = 24.2 / 33.6` (and `m6_unified` `20.8 / 33.3`)? Is it `err_budget=1.5`, `lip_L` clamping, or `max_hops=3`? What exact fix preserves the stability theorem while eliminating runaway truncation?
   - Given `m5_hegel` had `joint_route=180` and `pareto_hypervolume_3d=0.000000` (Goal 0 = `0%`), once `RC-1/3/4` fix Goal 0 copying, what minimal change ensures `m5_hegel` shows genuine **Pareto HV & worst-goal-floor gains** over `m5_vanilla`/`b1_symtree`?
   - With `jtl110gpu2` (2× 3080 Ti), `jtl311linux` (2× 2080), `node007` (4× 10.8 GB), and ~7 hours left, propose the exact **Wave-2.5 + Wave-3 run matrix** (`steps`, `lr`, `batch_pairs`, `width`, `state_dim`, `M6_unified` tuned composition, and `R6_FrozenQwenCanary`).
