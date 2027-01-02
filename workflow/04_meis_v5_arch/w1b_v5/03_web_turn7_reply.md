03_web_turn7_dossier.md文档02_w1b_v5_scoreboard.md文档05_plan_fidelity_and_integrity_audit(20270102-135931).md文档

[MEIS v5 — Turn 7 Delta Update on Canonical Thread meis-v5-hegel-attn-gpt]

Repository: https://github.com/erzhu419/MEIS
Branch: meis-v5-hegel-attention
Pushed HEAD (results + forensics + scoreboard + audit + dossier): 109c4bb2ee6d381d698f91e4006b8ad5b74a50c1 (code HEAD: 72c747d2bc59ff2bb3b10e3f504db1383bd471fe).
Attached: 03_web_turn7_dossier.md (executive delta + sd(z_-) smoking gun + 3 questions), 02_w1b_v5_scoreboard.md (strict 3-task ledger, full v3/v4/v5 comparison, all 8 Turn-6 matched diagnostics, 3 layouts & controls), 05_plan_fidelity_and_integrity_audit.md (Turn-6 fidelity matrix, Tier-L Pass 1 PASS_P0_ZERO, 133/133 pytest, honest disclosures). Raw JSON committed at workflow/04_meis_v5_arch/w1b_v5/04_w1b_v5_forensics.json.

Headline summary (1,477.62 GPU-s = 0.4104 GPU-h <= 1,800.0 s cap, 3/3 done, 0 failed, jtl110gpu:0 only, node007 excluded, peak 5,483 MiB):
- Turn-6 Decision Tree Row 2 fired cleanly (NO auto w1b_v6 / K=8 training):
  * Singleton CE anchor (scale=16.0, weight=sqrt(2)/15 inside stages["bucket"]) boosted u=96 dir_grad_norm 4.6x (0.00947->0.04368), lifted F1 std/reord to 0.883/0.883 (+11.0 pp vs v4, +21.1 pp vs v3!; sorted bkt d1=0.875 [112/128], d2=0.891 [114/128]), lowered FW_ppl/WT_ppl to 964.55/2,068.15, and kept P1-P7 7/7 TRUE, G0/G1=0.0, FP32 equiv<=1.43e-6, F2 M1-M6=1.000/M7=0.977, physical M7=0.969 (within_page=1.000 [62/62]), F3 typed=1.000 (0/2,688), F3 learned=0.992 (1/2,688), sole_auth=1,920/1,920.
  * Singleton recovery: d1 sing=0.9766 (>=95% target MET!, avg_gap=0.4148, K8_lme t16=0.9906); d2 sing=0.9297 (+7.03 pp vs v4, avg_gap=0.4272, K8_lme t16=0.9699).
  * K=4 exh_6435 still < 0.90: d1=0.8618 (t16=0.8616, 8p=0.8635), d2=0.8312 (t16=0.8308, 8p=0.8279) — still ~1.5-2.0 pp below v3 zero-retrain K=4 rescore (0.8769/0.8516 at t16).
  * Smoking gun: both K=4 runs doubled distractor dispersion sd(z_-) alongside avg_gap (d1: 0.0661->0.1213->0.1389; d2: 0.0796->0.1341->0.1592), keeping SNR=gap/sd flat/lower (d1: 3.27->2.62->2.99; d2: 3.08->2.49->2.68), pooled p05=-1.177/-1.592, and fail|sing=13.4%/15.6%.
  * Every K8_max matches A_sing + (1-A_sing)*7/15 to 4 decimal places.

Please respond in English with a sharp, constructive ruling covering the 3 questions in Section 3 of 03_web_turn7_dossier.md:
1. Compression-frontier interpretation (additive pair-sum K=4 @ d=128 vs iso-byte dimension compression K=8 @ d_dir=64 at 1,024 B/page & 512 MACs/page).
2. Next-step ruling: (a) <= 0.5 GPU-h iso-byte K=8 @ d_dir=64 pilot, (b) unlock Week-1c 10-arm x 3-seed now, or (c) alternative compression structure.
3. Formal verdict line and exact contract/gates (Week-1c status, HOLD_LEGACY_12_SLOT_RERUN, REGIME_M_HOLD, PAPER_OFF).

# MEIS v5 — Turn 7 ruling

**Choose (a). Approve one final iso-byte architecture check with K=8, d_dir=64, capped at 0.5 GPU-h. Close K4 objective tuning permanently for this development cycle.**

The singleton anchor has substantially repaired identity resolution. The remaining question is whether MEIS can preserve that resolution while compressing the directory by 2×.

I reviewed all three attachments against the pinned repository, including the [directory implementation](https://github.com/erzhu419/MEIS/blob/109c4bb2ee6d381d698f91e4006b8ad5b74a50c1/meis_v5/arms.py#L493-L590) and [raw forensic results](https://github.com/erzhu419/MEIS/blob/109c4bb2ee6d381d698f91e4006b8ad5b74a50c1/workflow/04_meis_v5_arch/w1b_v5/04_w1b_v5_forensics.json).

## 1. Compression-frontier interpretation

**I agree with the architectural pivot.** The evidence justifies closing objective tuning, although it does not establish a mathematical upper bound on achievable K4 accuracy.

### 1.1 The strongest evidence is the conditional error decomposition

Using the exact forensic values,

$$
P(S\mid F)=
\frac{P(S)P(F\mid S)}{1-A_{\mathrm{exh}}},
$$

where $S$ denotes correct singleton identification and $F$ denotes exhaustive page-selection failure.

| v5 diagnostic | Dynamic d1 | Dynamic d2 |
| --- | --- | --- |
| Singleton accuracy | 97.66% | 92.97% |
| Own-K4 exhaustive accuracy | 86.18% | 83.12% |
| Page failure given correct singleton | 13.43% | 15.60% |
| **Share of page errors with correct singleton** | **94.85%** | **85.93%** |
| K4 exhaustive at $\tau=16$ | 86.16% | 83.08% |
| K8 LME at $\tau=16$ | 99.06% | 96.99% |
| **Same-checkpoint readout improvement** | **+12.89 pp** | **+13.91 pp** |

This is compelling evidence that additive aggregation is now the dominant bottleneck.

The SNR evidence reinforces that conclusion. However, sd(z_-) alone cannot establish causality. Isolated F1 has an even larger dispersion of 0.1666 and achieves 99.36% exhaustive accuracy because its separation gap is substantially larger.

Two forensic qualifications should enter the archive.

- The reported fail|sing uses each model's native K and temperature. Consequently, v3's value measures K1 failure and is unsuitable for a strictly matched K4 comparison.
- The eight-priority range reaches approximately 1.95 pp on v4 d2. The broader conclusion about limited priority sensitivity survives.

### 1.2 Why additive pooling loses useful information

For a pair of singleton similarities $a,b$, K4 currently uses

$$
s_4=\frac{\tau(a+b)}{\sqrt{2}}.
$$

The corresponding exact singleton LME contribution is

$$
\begin{aligned}
s_8
&=\log\frac{e^{\tau a}+e^{\tau b}}{2}\\
&=\frac{\tau(a+b)}{2}
+\log\cosh\left(\frac{\tau(a-b)}{2}\right).
\end{aligned}
$$

The second term retains within-pair contrast.

A strong target paired with a weak companion can have the same additive summary as two moderate distractors. Their singleton LME contributions can nevertheless differ substantially.

**This is the architectural reason to investigate dimension compression.** It preserves individual address identities and eliminates companion-pair interference.

### 1.3 The actual compression frontier

| Directory | Nominal BF16 bytes/page | Dot-product MACs/page | Identity aggregation |
| --- | --- | --- | --- |
| K1 × 128 | 256 | 128 | Eight-way |
| K4 × 128 | 1,024 | 512 | Pairwise |
| **K8 × 64** | **1,024** | **512** | **None** |
| K8 × 128 | 2,048 | 1,024 | None |

There are two important qualifications.

First, the current implementation constructs FP32 summaries and rebuilds them during lookup. The 1,024-byte figure is a proposed BF16 directory-storage budget. Equal dot-product MACs also leave projection, reduction, memory-access and kernel costs unmatched. Measure actual performance before claiming a speedup.

Second, **K8 with page size eight scores every compressed public address**. Its directory search complexity is $O(Nd_{\mathrm{dir}})$. Hierarchical selection still restricts expensive header inspection and payload access, but directory search itself becomes a flat compressed-key scan.

That distinction matters for the eventual scientific claim.

---

## 2. Approve the iso-byte architecture check

### 2.1 Locked experimental contract

Name this experiment W1B_ISOBYTE_K8D64. It is a new architecture check with the Week-1b-v5 objective frozen.

YAML

```
experiment: W1B_ISOBYTE_K8D64
arm: c4_rtr
seed: 501
initialization: fresh
updates: 512
lr_total_updates: 512
charged_canary_updates: 96
eval_updates: [64, 512]

data:
  split: dev
  dev_seed: 202702
  families: 128
  text_length: 4096
  synthetic_worlds_per_update: 72
  supervised_answer_tokens_per_update: 216

directory:
  page_size: 8
  num_prototypes: 8
  address_dim: 128
  directory_dim: 64
  page_key: [512, 64]
  q_bucket: [128, 64]
  mode: norm_additive
  aggregation: logmeanexp
  tau_init: 16.0
  tau_bounds: [1.0, 64.0]
  training_layout: random_balanced
  supervision: exhaustive_balanced
  singleton_ce_scale: 16.0
  singleton_ce_weight: 0.09428090415820634

systems:
  gpu: jtl110gpu:0
  excluded_node: node007
  cumulative_scheduler_gpu_seconds: 1800
  peak_vram_gib_limit: 10.8
  automatic_retry: false
```

**Only the directory projections change.** Preserve the backbone, _binding_vectors, fine retrieval, validity heads, relational attention, role-specific matching, payload authorization, optimizer, curriculum and benchmark generators.

Three implementation details are mandatory.

1. Introduce a separate directory_dim. The current allocation at arms.py:511 hardcodes address_dim.
2. Preserve initialization pairing. Construct the original untrained seed-501 initialization, retain the first 64 output rows of both directory projections, preserve all common parameters bitwise and restore the original post-initialization RNG state. Otherwise the dimension change silently alters downstream weights and training layouts.
3. Preserve FP32 training and reference scoring. Separately validate actual BF16 directory storage with FP32 accumulation for both K4 and K8. Report routing changes, vector bytes, metadata, construction cost and lookup latency.

### 2.2 Exact K8 supervision

Retain the same objective,

$$
L_{\mathrm{bucket}}
=L_{\mathrm{exh},8}
+\frac{\sqrt2}{15}\operatorname{CE}(16z,t).
$$

K8 admits a particularly clean exhaustive implementation. Define

$$
p_i=\operatorname{softmax}(\tau z)_i.
$$

For each balanced partition, let $G$ be the eight-element page containing the target. Then

$$
\boxed{
L_{\mathrm{exh},8}
=-\frac1{6435}\sum_G
\log\left(\sum_{i\in G}p_i\right)
}
$$

This is exactly the existing two-page LME cross-entropy.

A vectorized implementation can avoid constructing the repeated prototype gathers.

Python

```
# P: [6435, 16] canonical binary partition matrix
# z: [16] normalized singleton similarities

x = tau * z.float()
shift = 0.5 * (x.max() + x.min())
w = torch.exp(x - shift)

left = P @ w
right = (1.0 - P) @ w

sign = 2.0 * P[:, target] - 1.0
margin = sign * (left.log() - right.log())

loss_exh = F.softplus(-margin).mean()
loss_sing = F.cross_entropy(
    (16.0 * z).unsqueeze(0), target_tensor
)
stages["bucket"] = loss_exh + (sqrt(2) / 15) * loss_sing
```

Use genuine FP32 operations and verify logits, losses and gradients against the indexed logsumexp reference before execution.

I independently checked the loss identity and gradient numerically on synthetic scores across all 6,435 partitions. Maximum loss discrepancy was $8.9\times10^{-16}$ in FP64, with maximum directional gradient discrepancy $3.2\times10^{-9}$.

### 2.3 One new decisive diagnostic

K8 provides an exact worst-layout certificate.

Let $p^-_{(1)},\ldots,p^-_{(15)}$ be distractor probabilities in ascending order. Define

$$
C=p_t+\sum_{j=1}^{7}p^-_{(j)}-\frac12.
$$

Then

$$
\boxed{C>0\iff\text{all 6,435 balanced partitions succeed}}
$$

under strict positive-margin scoring.

Report the fraction of families satisfying this certificate, together with its median and fifth percentile.

Also add a **flat compressed-key control** using the identical 16 singleton scores, globally selecting the top eight headers before the identical fine reader and single authorized payload. Report its performance against page selection and the singleton top-1 control.

This will identify whether physical page grouping contributes useful selectivity beyond compressed address resolution. Neither diagnostic introduces an additional training arm.

### 2.4 Strict repricing

Preserve the Turn-6 formula exactly.

$$
\boxed{
S_{\mathrm{sched}}
+1.10(416t_{75}+E_{64})
+300
\le1800
}
$$

- $S_{\mathrm{sched}}$ includes all charged scheduler GPU-seconds through update 96.
- $t_{75}$ is the measured 75th-percentile update time over updates 65–96.
- $E_{64}$ is the complete measured development evaluation time.
- The 300-second reserve covers diagnostics and overhead.

The previous forecast was 1,714.93 seconds, leaving only 85.07 seconds of forecast headroom. Reprice from the new canary.

Enforce the cumulative cap through the external scheduler watchdog. Any additional GPU checkpoint evaluation is chargeable. Reuse detached similarities for CPU diagnostics.

---

## 3. Graduation gates and Week-1c disposition

### 3.1 Iso-byte graduation gates

**No relaxation of the existing directory thresholds.**

| Gate | Locked requirement |
| --- | --- |
| P1–P7 | Preserve every applicable existing threshold |
| V2-A | Sorted page accuracy ≥90% separately on d1, d2, isolated and M4 |
| V2-B | Gold-page EM ≥60% on each dynamic depth |
| V2-C | M4 ≥90% and within 5 pp of direct pointer |
| V2-D/E | Learned paired alias ≥80%, typed false NULL ≤5%, learned joint ≥25% |
| V3-A | Exhaustive accuracy ≥90% separately on all four panels, random-layout P3/P4/V2-A/B/C pass, stratified isolated/M4 ≥90% |
| V3-B/C | Scope and duplicate-swap ≥80%, learned joint ≥50%, other-17 errors ≤14 |
| Physical M7 | ≥90% matched responsiveness |
| Integrity | G0/G1 exact zero, FP32 equivalence ≤$10^{-5}$, zero unauthorized payload reads |
| Iso-byte validation | BF16 stored-directory routing also passes V2-A and V3-A, documented bytes and measured costs |
| Systems | ≤1,800 cumulative GPU-s, peak <10.8 GiB |

Every discrete 90% gate requires **116/128** successes. Preserve exact shared layouts for binding ablations.

Keep singleton accuracy ≥95% on both depths as a mechanistic target. Exhaustive page accuracy remains the decisive compression gate.

The four-premise failure remains a mandatory disclosure and pre-Regime-M blocker.

### 3.2 Week-1c matrix

**Retain all three trained directory configurations if the pilot graduates.** I recommend an explicit amendment to **11 arms × 3 seeds = 33 runs**, subject to the existing GPU-hour ceiling.

| ID | Architecture |
| --- | --- |
| A0 | full_causal |
| A1 | swa_256 |
| A2 | local4_swa12 |
| A3 | c3_loglinear |
| A4 | c1_sparse |
| A5 | c1_diff |
| A6 | direct_ptr |
| A7 | c2_fixed |
| A8 | c4_rtr_K1_D128 |
| A9 | c4_rtr_K4_D128 |
| **A10** | **c4_rtr_K8_D64** |

Apply identical singleton anchoring to A8–A10.

The primary compression comparison is **A10 versus A9**. Removing A9 would sacrifice the direct, equal-byte comparison that motivated this experiment. A8 establishes the lower-cost directory reference.

Preserve seeds 511/512/513, 512 updates, fresh confirmation seed 202705, 512 confirmation families, matched structured readers, native competing-value C1 training, paired family-level analysis and multiplicity correction.

Retain the **10 GPU-h target and 16 GPU-h hard ceiling**, with first-seed canary repricing before replication. No confirmation families may be opened during the iso-byte pilot.

### 3.3 Final decision tree

| Iso-byte outcome | Ruling |
| --- | --- |
| All graduation gates pass | UNLOCK_WEEK1C_MATCHED_CONFIRMATION |
| Singleton deteriorates and exhaustive accuracy fails | Investigate the 64-dimensional destination representation |
| Singleton remains strong and exhaustive accuracy fails | Investigate page-mass competition and compression structure |
| FP32 passes but BF16 routing fails | Hold the iso-byte claim and investigate numerical robustness |
| Flat control matches or dominates hierarchical routing | Retain the accuracy result and narrow the hierarchical contribution claim |
| Integrity or budget failure | Stop and preserve the diagnostic archive |

No automatic K8×128 training, temperature sweep, objective repair or additional architecture search.

---

## Formal verdict

**APPROVE_W1B_ISOBYTE_K8D64_ARCHITECTURE_CHECK — CAP_0.5_GPU_H**

**CLOSE_K4_OBJECTIVE_TUNING — HOLD_WEEK1C_EXECUTION_PENDING_ISOBYTE**

**HOLD_LEGACY_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF**

The most promising research direction is now **identity-preserving directory compression combined with conditional address construction and selective payload consumption**. The proposed pilot directly tests whether MEIS can retain those properties at half the full-address directory storage cost.

No repository files were modified or GPU jobs launched during this review.
