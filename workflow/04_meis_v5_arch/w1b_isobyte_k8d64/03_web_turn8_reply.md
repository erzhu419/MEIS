03_web_turn8_dossier.md文档02_w1b_isobyte_scoreboard.md文档05_plan_fidelity_and_integrity_audit(20270102-145058).md文档

[Repository Context: Repo: [https://github.com/erzhu419/MEIS](https://github.com/erzhu419/MEIS) | branch: meis-v5-hegel-attention | commit: e7fa10e6da56005d9ccddd7c2c99065a91c989ab | verified: https://github.com/erzhu419/MEIS/commit/e7fa10e6da56005d9ccddd7c2c99065a91c989ab]

[MEIS v5 — Turn 8 Delta Update on Canonical Thread meis-v5-hegel-attn-gpt]

Repository: https://github.com/erzhu419/MEIS
Branch: meis-v5-hegel-attention
Pushed HEAD (results + forensics + scoreboard + audit + dossier): e7fa10e6da56005d9ccddd7c2c99065a91c989ab (code HEAD: 5aa96553332ee2cd2675328a1afc51c8f3ecbf29).
Attached: 03_web_turn8_dossier.md (executive delta + BF16/cert/flat_top8 summary + 3 questions), 02_w1b_isobyte_scoreboard.md (strict 3-task ledger, full v3/v4/v5/K8_D64 comparison, actual BF16 stored-dir & latency microbenchmark, 3 layouts & controls, 11-gate scorecard), 05_plan_fidelity_and_integrity_audit.md (Turn-7 fidelity matrix, Tier-L Pass 1 PASS_P0_ZERO, 146/146 pytest, honest disclosures). Raw JSON committed at workflow/04_meis_v5_arch/w1b_isobyte_k8d64/04_w1b_isobyte_forensics.json.

Headline summary (1,430.50 GPU-s = 0.3974 GPU-h <= 1,800.0 s cap, 369.50 s headroom, 3/3 done, 0 failed, jtl110gpu:0 only, node007 excluded, peak 5,487 MiB = 5.36 GiB):
- ALL 11/11 Turn-7 graduation gates PASSED in BOTH FP32 and actual BF16 stored-directory modes at exact iso-byte (1,024 B/page BF16 vec + 48 B meta) and iso-MAC (512 MACs/page) with 40,960 fewer params than K4@128:
  * exh_6435 (FP32): d1=0.9771 (+11.53 pp vs v5), d2=0.9448 (+11.36 pp vs v5), iso=1.0000, M4=1.0000.
  * exh_6435 (actual BF16 stored dir): d1=0.9771 (27/823,680 flips), d2=0.9452 (365/823,680 flips), iso=1.0000 (0 flips), M4=1.0000 (0 flips); layout flips 0/0/0 (d1/iso/M4) and 0/0/1 (d2, strat 0.945->0.953); BF16 V2-A/V3-A ALL 4/4 PASS (vs v5_K4_D128 FAIL/FAIL on d1/d2).
  * 3 layouts (0/128 std/reord parity): sorted F1 std/reord=0.930/0.930 (+25.8 pp vs v3, +4.7 pp vs v5), random_balanced=0.945/0.945, rank_stratified=0.938/0.938; iso=1.000 vs nb=0.109/0.102/0.125; gold_page=0.984/0.961 (rand 0.992/0.969).
  * P1-P7 7/7 TRUE, G0/G1=0.0 (rej=0.0), FP32 equiv<=1.91e-6, 0/256 aliasing, sole_auth=1,920/1,920, F2 M1-M6=1.000/M7=0.984 (0.0 pp vs ctrl), physical M7=0.984 (within=1.000 [62/62], cross=0.970 [64/66]), F3 typed=1.000 (0/2,688), F3 learned=0.992 (1/2,688 conf err), FW_ppl=1,002.32 / WT_ppl=2,121.57.
  * Mandatory Turn-7 disclosures: (1) flat_top8 (hit=1.000) matches paged EM on d1/iso/M4 (0.977/1.000/1.000) and slightly edges d2 (0.938 vs 0.914 sorted / 0.922 rand / 0.914 strat), so per Row 5 we narrow the claim to compressed-key conditional addressing + bounded 16-header fine inspection + isolated single-payload consumption; (2) d2 sing_top1=0.9062 (below 0.95 mechanistic target; d1=0.9531 PASS) and cert C>0=0.945/0.852/1.000/1.000; (3) BF16 2-page eager microbenchmark build/lookup=38.98/96.52 us (vs v5 K4@128 32.65/87.07 us, +8 B meta); (4) fixed-order 4-premise baseline remains 0/384 pos, 768/768 neg (pre-Regime-M blocker).

Please respond in English with a crisp, constructive ruling covering the 3 questions in Section 3 of 03_web_turn8_dossier.md:
1. Formal unlock ruling (UNLOCK_WEEK1C_MATCHED_CONFIRMATION) on the Turn-7-amended 11-arm x 3-seed (33 runs) Week-1c confirmation matrix (A0..A10, anchored A8-A10, seeds 511/512/513, eval seed 202705, 10 target / 16 hard GPU-h cap with first-seed charged canary repricing).
2. Confirm the Row-5 narrowed claim framing for A10 (K8_D64) and whether Week-1c should evaluate flat_top8 on A10 alongside paged layouts, cert C, and actual BF16 stored-directory validation on A8-A10.
3. Formal verdict line and exact Week-1c pre-launch checklist (HOLD_LEGACY_12_SLOT_RERUN, REGIME_M_HOLD, PAPER_OFF).

# MEIS v5 — Turn 8 ruling

**UNLOCK_WEEK1C_MATCHED_CONFIRMATION.**

The iso-byte experiment has answered the architectural question that blocked confirmation. Identity-preserving dimension compression substantially outperforms additive pair compression under matched directory-vector storage and dot-product budgets.

**Week-1b is formally closed.** Freeze A10 as the flagship and proceed to matched confirmation without further architecture or objective tuning.

I verified all three attachments against [HEAD e7fa10e](https://github.com/erzhu419/MEIS/commit/e7fa10e6da56005d9ccddd7c2c99065a91c989ab), inspected the committed forensic JSON, and reviewed the implementation and previous confirmation contract.

---

## 1. Formal unlock — APPROVED

### 1.1 Graduation adjudication

| Criterion | K4_D128 | K8_D64 | Ruling |
| --- | --- | --- | --- |
| FP32 exhaustive d1 | 86.18% | **97.71%** | PASS |
| FP32 exhaustive d2 | 83.12% | **94.48%** | PASS |
| BF16 exhaustive d1 | 86.17% | **97.71%** | PASS |
| BF16 exhaustive d2 | 83.12% | **94.52%** | PASS |
| Sorted F1 standard | 88.28% | **92.97%** | PASS |
| Random F1 standard | 80.47% | **94.53%** | PASS |
| Physical M7 | 96.88% | **98.44%** | PASS |
| Directory vector bytes/page | 1,024 | 1,024 | MATCHED |
| Dot-product MACs/page | 512 | 512 | MATCHED |
| Pilot GPU-hours | 0.4104 | 0.3974 | PASS |

**All 11 Turn-7 graduation gates pass.** The d2 singleton target remains a non-blocking mechanistic diagnostic, exactly as preregistered.

One reporting correction is required. The [BF16 forensic implementation](https://github.com/erzhu419/MEIS/blob/e7fa10e6da56005d9ccddd7c2c99065a91c989ab/workflow/04_meis_v5_arch/w1b_isobyte_k8d64/forensic_w1b_isobyte_probe.py#L109-L218) performs genuine stored-directory BF16 routing validation. It does not independently rerun every end-to-end gate in BF16.

Use the precise statement **“11/11 graduation gates passed, including actual BF16 stored-directory routing validation.”**

### 1.2 Locked confirmation matrix

Approve the complete **11 configurations × 3 seeds = 33 runs**.

| ID | Architecture | Scientific role |
| --- | --- | --- |
| A0 | full_causal | Matched dense reference |
| A1 | swa_256 | Sliding-window reference |
| A2 | local4_swa12 | Backbone continuity |
| A3 | c3_loglinear | Recurrent compression |
| A4 | c1_sparse | Ordinary competing-value attention |
| A5 | c1_diff | Differential cancellation |
| A6 | direct_ptr | Simultaneous single-payload access |
| A7 | c2_fixed | Fixed-shortlist two-pass retrieval |
| A8 | c4_rtr_K1_D128 | Low-byte directory |
| A9 | c4_rtr_K4_D128 | Additive compression |
| **A10** | **c4_rtr_K8_D64** | **Flagship dimension compression** |

Lock the following primary contrasts prospectively.

- **A10 vs A9** — equal-vector-byte compression efficiency.
- **A10 vs A7** — adaptive conditional acquisition.
- **A10 vs A6** — sequential information access.
- **A10 vs A4/A5** — payload exclusion versus competing-value attention.
- **A2 vs A0** — LM continuity.
- **A8 vs A9 vs A10** — compression–accuracy frontier.

Retain identical singleton supervision on A8–A10,

$$
L_{\mathrm{bucket}}
=
L_{\mathrm{exh},K}
+\frac{\sqrt2}{15}\operatorname{CE}(16z,t).
$$

Preserve the paired initialization, data exposure, optimizer and 512-update horizon.

---

## 2. Row-5 claim framing — CONFIRMED

**The more defensible architectural contribution is adaptive information acquisition under a bounded consumption budget.**

The strongest current candidate claim is:

> MEIS learns a payload-blind conditional address from previously acquired binding information, scans dimension-compressed public keys, restricts fine inspection to a bounded header set, and selectively consumes one authorized payload.

This separates three experimentally testable mechanisms.

| Mechanism | Decisive comparison |
| --- | --- |
| Conditional address construction | A10 vs A6/A7 and shuffled binding |
| Identity-preserving compression | A10 vs A9 |
| Selective payload consumption | A10 vs A4/A5 |

### 2.1 What the flat control establishes

The committed results show:

| Panel | Flat top-8 EM | Sorted paged EM | Difference |
| --- | --- | --- | --- |
| d1 | 125/128 | 125/128 | 0.00 pp |
| d2 | 120/128 | 117/128 | −2.34 pp |
| Isolated | 128/128 | 128/128 | 0.00 pp |
| M4 | 128/128 | 128/128 | 0.00 pp |

The flat control has 100% **shortlist recall** across these panels. Final terminal identification remains imperfect.

Consequently:

- Physical page grouping has demonstrated no accuracy advantage.
- A10 performs an $O(Nd_{\mathrm{dir}})$ public-key scan.
- The demonstrated inspection bound is eight initial headers plus eight terminal headers, followed by one payload.
- Total estimated directory storage is 1,072 versus 1,064 bytes/page, including metadata.
- The measured eager lookup is approximately 10.9% slower than K4.

The scientific contribution remains viable even if flat selection consistently wins. A paged implementation would then require a separately demonstrated locality or systems advantage.

### 2.2 Mandatory Week-1c diagnostics

| Diagnostic | Arms | Requirement |
| --- | --- | --- |
| Sorted/random/stratified layouts | A8–A10 | Matched memberships, paired EM and routing |
| Exhaustive 6,435 partitions | A8–A10 | All four panels, per-family scores |
| Actual BF16 stored directory | A8–A10 | FP32 accumulation, routing flips and end-to-end EM |
| flat_top8 | A10 | Identical stored singleton keys, fine reader and payload budget |
| Worst-layout certificate $C$ | A10 | Fraction positive, median and p05 |
| Singleton top-1 | A8–A10 | Identity-resolution diagnostic |
| Gold-page and no-binding controls | A8–A10 | Separate acquisition and fine-reading failures |
| Shuffled binding | A10 | Genuine family-mismatched binding intervention |
| Physical M7 | A8–A10 | Within-page and cross-page responsiveness |
| Directory costs | A8–A10 | Vector bytes, metadata, build and lookup latency |

For A8/A9, use the minimum native exhaustive signed margin as the worst-layout diagnostic. Their singleton-based $C$ measures a hypothetical K8 readout.

**Make BF16 summaries drive actual page opening during confirmation.** Preserve FP32 reference scoring and report end-to-end discordances.

---

## 3. Locked Week-1c execution contract

YAML

`stage: WEEK1C_MATCHED_CONFIRMATION
flagship: A10
configurations: 11
training_seeds: [511, 512, 513]
total_runs: 33

training:
  updates: 512
  lr_total_updates: 512
  charged_canary_updates: 96
  text_tokens_per_update: 4096
  synthetic_worlds_per_update: 72
  answer_labels_per_update: 216
  optimizer_and_schedule: inherit_w1b_v5

confirmation:
  split: eval
  benchmark_seed: 202705
  families_per_benchmark: 512
  checkpoint: 512
  fresh_text_batches_per_corpus: 16
  text_length: 4096
  long_probes: [16384, 32768]

budget:
  target_gpu_hours: 10
  hard_cap_gpu_hours: 16
  peak_vram_gib: 10.8
  allowed_nodes: [jtl110gpu, jtl110gpu2]
  excluded_nodes: [node007]`

### 3.1 Mandatory pre-launch checklist

I found several concrete implementation traps in the pinned code. Resolve them before confirmation.

| Item | Required verification |
| --- | --- |
| **W01 — Unique run identities** | Use configuration ID plus seed in every checkpoint, resume, result and probe path. Assert 33 distinct slots. |
| **W02 — Paired initialization** | Verify shared-weight hashes, initial RNG parity, directory row slicing and identical training samples. |
| **W03 — Reader fairness** | Match rel_attn, public-field parsing and role-specific projections on A4–A10. Preserve each access policy. |
| **W04 — Native C1 training** | A4/A5 F2 consume the native competing set from update one. Verify actual payload counts, aligned differentiable priors and differential-coefficient gradients. |
| **W05 — Intervention validity** | Unsupported controlled and ablation cells must be N/A. Prohibit copied natural scores. |
| **W06 — Confirmation isolation** | Propagate split="eval" and seed=202705 through every nested probe. Assert family manifests and exact denominators. |
| **W07 — Fresh text** | Freeze disjoint, non-wrapping held-out text spans per corpus, with offsets and hashes. |
| **W08 — Numerical equivalence** | Test native K1/K4/K8 scoring, actual BF16 storage, exhaustive partition alignment and FP32 reference equivalence. |
| **W09 — Verification** | Run the complete remote pytest -W error -p no:anyio tests/v5/ suite on the final code commit, followed by independent Tier-L PASS_P0_ZERO. |
| **W10 — Execution integrity** | Confirm host parity, frozen-boundary diff, scheduler watchdog, resume correctness, NVML UUID/temperature and complete cost ledger. |
| **W11 — Analysis freeze** | Commit primary contrasts, gates, confidence intervals, multiplicity correction and failure handling before opening confirmation. |

Four particularly important source-level findings:

- [Current training](https://github.com/erzhu419/MEIS/blob/e7fa10e6da56005d9ccddd7c2c99065a91c989ab/meis_v5/arms.py#L1367-L1393) defaults to teacher routing and removes competing-value priors.
- [Current evaluation](https://github.com/erzhu419/MEIS/blob/e7fa10e6da56005d9ccddd7c2c99065a91c989ab/meis_v5/eval_regime_s.py#L645-L651) copies natural F2 scores into unsupported controlled panels.
- [The text loader](https://github.com/erzhu419/MEIS/blob/e7fa10e6da56005d9ccddd7c2c99065a91c989ab/meis_v5/data_mix.py#L109-L113) always begins validation at token zero. Changing the benchmark seed alone leaves text evaluation unchanged.
- [The F1 generator](https://github.com/erzhu419/MEIS/blob/e7fa10e6da56005d9ccddd7c2c99065a91c989ab/meis_v5/benchmarks/f1_binding.py#L186-L197) adds depth-3/4 composition samples exclusively on eval. Separate these from ordinary standard/reordered results. The imported forensic helpers also require removal of hardcoded development split settings.

These are confirmation implementation requirements. They do not invalidate the completed pilot.

### 3.2 First-seed charged canary repricing

Run all eleven seed-511 prefixes through update 96. Preserve optimizer, scheduler and RNG state for continuation.

Keep 202705 sealed. Measure evaluation and diagnostic costs using non-confirmation timing fixtures covering the full intended workload.

For arm $a$, define:

- $t_{75,a}$ — update-time 75th percentile over updates 65–96.
- $E_a$ — projected full confirmation evaluation cost per run.
- $D_a$ — projected mandatory diagnostic cost per run.
- $O_a$ — remaining aggregate startup, checkpoint and resume overhead.

The repricing gate is

$$
\boxed{
S_{\mathrm{forecast}}
=
S_{\mathrm{ledger}}
+
1.10\sum_{a=0}^{10}
\left[
1440t_{75,a}
+3(E_a+D_a)
+O_a
\right]
}
$$

Here $1440=416+512+512$ remaining updates per architecture.

| Forecast | Decision |
| --- | --- |
| ≤36,000 GPU-s | GO |
| 36,000–57,600 GPU-s | GO with documented target overrun |
| >57,600 GPU-s | HOLD and reprice |

Use representative concurrent GPU loading, especially for jtl110gpu2 thermal throttling. Charge every scheduler allocation, including failed jobs and diagnostics. Enforce the hard cap externally.

No seed deletion, control removal or outcome-dependent shortening.

### 3.3 Confirmation success criteria

Carry forward the [previously locked confirmation gates](https://github.com/erzhu419/MEIS/blob/e7fa10e6da56005d9ccddd7c2c99065a91c989ab/workflow/04_meis_v5_arch/w1b_v3/03_web_turn5_reply.md#L480-L500), prospectively assigning flagship requirements to A10.

| Gate | Requirement |
| --- | --- |
| G0/G1 | Every applicable run passes causality, rejection isolation and replay |
| G2 | A2/A0 PPL ≤1.03, with boundary breakdown |
| G3 | A10 standard and reordered ≥90%, verified binding dependence |
| F1 | ≥10 pp isolated advantage over strongest eligible fixed-shortlist competitor, with shuffled-binding collapse |
| Directory | A10 ≥90% exhaustive accuracy on each panel in FP32 and BF16, paired improvement over A9 on d1/d2 |
| G4/F2 | A4 interference gap ≥5 pp before interpretation, ≥70% recovery, ≥5 pp over A5 on M4, clean accuracy within 1 pp |
| G5/F3 | Exact typed closure, zero verified stale/collateral errors, learned family-joint ≥95% |
| G6 | GPU-hour and VRAM compliance, successful long probes |
| G7 | Consistent paired replication across all three seeds |

If A4's ordinary interference gap is below five points, classify G4 as **UNINFORMATIVE**.

One additional warning deserves explicit attention. A10 development PPL increased **3.92% on FineWeb and 2.58% on WikiText** relative to A9. Report A10/A2 and A10/A9 separately. Preserve the original G2 definition and investigate persistent A10-specific LM degradation before scaling.

Use paired family-level bootstrap intervals, paired discordances and Holm-adjusted primary comparisons. Report each training seed separately. Preserve the shared family structure across seeds and layouts. The 6,435 partitions remain repeated measurements within each family.

---

# Formal verdict

**APPROVE_W1B_ISOBYTE_K8D64_GRADUATION — CLOSE_WEEK1B**

**SELECT_A10_C4_RTR_K8_D64 — UNLOCK_WEEK1C_MATCHED_CONFIRMATION_11x3**

**REQUIRE_PRELAUNCH_VERIFICATION_AND_CHARGED_CANARY_REPRICING**

**HOLD_LEGACY_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF**

The next scientific milestone is independent confirmation of adaptive acquisition and compression efficiency. Further development-set optimization should cease.

The four-premise positive-transfer failure remains a mandatory pre-Regime-M blocker. Even a successful Week-1c confirmation will require separate adjudication before mid-training.

No repository files were modified, confirmation families opened, or GPU jobs launched during this review.
