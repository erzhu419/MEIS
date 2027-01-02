03_web_turn2_dossier.md文档02_regime_s_scoreboard.md文档05_plan_fidelity_and_integrity_audit(20270102-093752).md文档

[Repository Context: Repo: [https://github.com/erzhu419/MEIS](https://github.com/erzhu419/MEIS) | branch: meis-v5-hegel-attention | commit: a2324efde8e9a541db9dabda5ec31f488c65c6f6 | verified: https://github.com/erzhu419/MEIS/commit/a2324efde8e9a541db9dabda5ec31f488c65c6f6]

Pre-send decision: REUSE existing canonical thread meis-v5-hegel-attn-gpt (6.3 Astra Pro max) for Turn-2 follow-up to Turn-1 approval (CONDITIONAL_GO_REGIME_S_DESIGN — SELECT_C4 — REGIME_M_HOLD — PAPER_OFF).

Please respond strictly in English.

All 12/12 Week-1a Regime S slots (t246294–t246305, 512 updates x 32,768 tok = 16.78M tok/run, real FineWeb-Edu + WikiText-103 + F1/F2/F3) are now complete, pushed on branch meis-v5-hegel-attention at commit a2324efde8e9a541db9dabda5ec31f488c65c6f6 (zero diff on frozen MEIS v1–v4 or Assumption-Agent paths).

Key verified headline results:
- Budget & Systems (G6 PASS): 7.059 GPU-h training + 4.000 overhead = 11.059 GPU-h (<= 24.0 GPU-h), peak VRAM 7.89 GiB (< 10.8 GiB), 16K/32K eval OK on all 12 slots, 10/10 post-d62bf2e slots logged valid NVML GPU-UUID & peak_temp_c 66–73°C (only pre-patch slot_08/slot_09 have null temp/uuid).
- Causality & Replay (G0/G1 PASS): G0 = 12/12 PASS (c4_rtr rejected_payload_max_abs_diff = 0.0); G1 = 10/10 applicable PASS (max_abs_diff = 0.0); F2 retrieval-controlled M6 invariance = 100.00% on all 6 c2_fixed/c4_rtr/direct_ptr slots.
- LM Continuity (G2 PASS): local4_swa12 FineWeb PPL 508.94 vs full_causal 570.11 (ratio 0.8927, 95% CI [0.8838, 0.9025], 16/0 batches, Holm p = 0.000427); c3_loglinear best overall (487.49 / Wiki 1092.5); c4_rtr s501 = 503.34 / Wiki 1111.7.
- Universal Synthetic EM Floor (G3/G5/G7/F1/F3 FAIL; G4/F2 UNINFORMATIVE): 0.00% across ALL 12 arms including full_causal (slot_01). Forensic checkpoint probe (04_checkpoint_forensics.json, n=64, jtl110gpu) shows:
  1. Pipeline starvation: left-padding <pad> consumed 91.67% (f1), 96.51% (f2), and 99.00% (f3) of synthetic tokens (7.94M / 16.78M total = 47.4% waste), leaving only 8,320 supervised answer tokens (34.7/symbol across base-240), drowned 53x by random base-240 synth_ntp history digits, with 0% learned-tier F3 training exposure (640 typed / 0 learned).
  2. Copy-induction never formed even under oracle_route (tHit=1.000): all 7 probed arms collapsed to constant tokens (480, 407, or 8) with answer_nll = 5.55–5.61 (> ln(240)=5.481). F3 circular_trap=100% is spurious constant ABSTAIN_ID=8 collapse.
  3. Mechanism signal already alive under starvation: c4_rtr valid head separated 0.912 vs 0.103 on f3_typed_surviving; c4_rtr f1_std pass1 binding hit = 59.4% (chance 12.5%); f2_M4_e2e bucket hit = 92.2% (chance 50%) and terminal hit = 20.3% (vs 17.2% direct_ptr/c2_fixed, chance 6.25%).

Please read the three attached files (03_web_turn2_dossier.md, 02_regime_s_scoreboard.md, 05_plan_fidelity_and_integrity_audit.md) and answer all 4 questions in Section 5 of the dossier concisely and decisively in English, giving a concrete locked Week-1b 3-arm pilot contract (<= 3 GPU-h) before any full 12-slot rerun.

# MEIS v5 — Turn 2 Architectural Ruling

**APPROVE_WEEK1B_THREE_ARM_REPAIR_PILOT — RETAIN_C4 — HOLD_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF**

Week-1a establishes that the proposed architecture is computationally feasible and that chunk-local encoding does not produce an early LM continuity disaster. It leaves the central synthetic mechanism question unresolved.

I verified all three attachments against [commit a2324ef](https://github.com/erzhu419/MEIS/commit/a2324efde8e9a541db9dabda5ec31f488c65c6f6), inspected the training, routing and evaluation implementations, and independently reproduced the generator statistics using CPU arithmetic.

**I found three additional implementation problems that must be addressed before Week-1b.** Packing alone will leave important failure modes intact.

---

# 1. Week-1a verdict and forensic corrections

## 1.1 Formal adjudication

| Gate | Verdict | Interpretation |
| --- | --- | --- |
| G0 | PASS | Tested causal isolation holds |
| G1 | PASS | Tested replay equivalence holds |
| G2 | PASS | No early chunk-local LM regression |
| G3 / F1 | FAIL — inconclusive mechanism comparison | Universal copy failure |
| G4 / F2 | UNINFORMATIVE | Ordinary reader has no measurable interference gap |
| G5 / F3 | FAIL — structural repair required | Additional validity and abstention defects |
| G6 | PASS | Hardware feasibility established |
| G7 | FAIL | No demonstrated architectural advantage |

**Override the automatically generated F1 recommendation to remove the second pass.** A shared zero-performance floor cannot distinguish the necessity of adaptive addressing.

The 16K/32K checks establish successful finite-logit execution. The [implemented long-context probe](https://github.com/erzhu419/MEIS/blob/a2324efde8e9a541db9dabda5ec31f488c65c6f6/meis_v5/eval_regime_s.py#L515-L527) does not measure long-context task accuracy.

Similarly, the excellent early PPL results justify retaining the four-layer encoder without a halo. They provide insufficient evidence for asymptotic LM superiority.

## 1.2 Correction — the 53× gradient-drowning explanation is incorrect

The [trainer](https://github.com/erzhu419/MEIS/blob/a2324efde8e9a541db9dabda5ec31f488c65c6f6/meis_v5/train_regime_s.py#L106-L174) normalizes each loss component by its own denominator.

The effective objective includes

$$
\mathcal L=
0.25\frac{\sum_{i=1}^{443779}\ell_i^{\rm synth}}{443779}
+
0.25\frac{\sum_{j=1}^{8320}\ell_j^{\rm ans}}{8320}
+\cdots
$$

The token-count ratio therefore does not establish a 53-fold gradient imbalance.

My independent reconstruction of seed 501 gives:

| Quantity | Reconstructed count |
| --- | --- |
| Synthetic non-padding targets | 443,779 |
| Random base-240 historical payload digits | **143,982** |
| Historical payload fraction | **32.44%** |
| Four-digit F1/F2 answer tokens | 7,680 |
| F3 abstention targets | 161 |
| Actual base-240 answer symbols | 8,159 |

The padding waste and low number of independent supervised worlds remain severe.

The deeper problem is **incorrectly routed copy supervision**.

If the selected record is wrong, its random payload is effectively independent of the correct answer. Training the decoder to predict the correct answer from this unrelated payload makes ignoring the memory interface an attractive solution.

Let $r$ denote terminal hit probability, and consider an idealized uniformly random alphabet of size $A$. For an observed selected symbol $V$,

$$
P(Y=V\mid V)=r+\frac{1-r}{A}.
$$

At $r=0.094$ and $A=240$, the observed symbol is correct only approximately 9.78% of the time.

This is a much more compelling explanation for the weak copy-learning signal than the raw 53× count ratio.

## 1.3 P0-1 — Routing supervision is inconsistent across arms

The [routing implementation](https://github.com/erzhu419/MEIS/blob/a2324efde8e9a541db9dabda5ec31f488c65c6f6/meis_v5/arms.py#L297-L458) resolves several forensic mysteries.

### C2's 100% binding hit is genuine but incomplete

C2 sees all eight F1 binding headers and only the first eight physical terminal records.

I independently reproduced its exact terminal availability:

| Population | Correct terminal inside C2 shortlist |
| --- | --- |
| Training, seed 501 | 647/1,280 |
| Forensic F1 standard | 33/64 |
| Evaluation standard | 258/512 |
| Evaluation reordered | 254/512 |

The standard and reversed layouts have complementary terminal coverage. C2 consequently has an approximately 50% average terminal-access ceiling under this design.

Moreover, when the target is outside its shortlist, C2 currently receives **no route loss**, including no binding loss.

### C4 has a different problem

| Forensic panel | Binding hit | Bucket hit | Terminal hit |
| --- | --- | --- | --- |
| F1 standard | 38/64 | 32/64 | 6/64 |
| F2 M4 | 6/64 | 59/64 | 13/64 |

C4's F1 bucket hit remains at chance. Its fine selection succeeds only $6/32=18.75\%$ conditional on bucket coverage.

The F2 bucket result is encouraging, but F2 already exposes the requested key in the query and sorts directory buckets by that key. It does not demonstrate adaptive multi-hop reasoning.

The route loss also omits fine-terminal CE on missed pages. Learning to enter the correct page can initially **increase** the reported loss by introducing a new CE component worth approximately $\ln8=2.079$ nats.

Therefore, 1.81 is not an interpretable common routing plateau.

**Required repair:** independently supervise binding, bucket and within-bucket terminal resolution, including training-only access to the correct bucket for auxiliary fine-address supervision.

---

## 1.4 P0-2 — The proposed F3 50/50 fix would introduce incorrect labels

The [F3 generator](https://github.com/erzhu419/MEIS/blob/a2324efde8e9a541db9dabda5ec31f488c65c6f6/meis_v5/benchmarks/f3_atms_revision.py#L162-L178) sets learned-tier eligibility to all True.

The [reader](https://github.com/erzhu419/MEIS/blob/a2324efde8e9a541db9dabda5ec31f488c65c6f6/meis_v5/arms.py#L400-L409) reuses this eligibility mask as its BCE supervision.

A naive tier-mixing repair would teach the learned validity classifier that every revoked record is valid.

Separate these fields immediately:

Python

`policy_eligible = (
    verified_closure
    if tier == "typed"
    else all_true_mask
)

# Training and evaluation metrics only
valid_target = [r.is_valid_gt for r in records]`

The second field must never participate in learned inference.

There is an additional expressivity problem. The current validity predictor scores each individual header against the isolated query. When upstream $A$ is revoked in $A\rightarrow B\rightarrow C$, the query and $C$'s own header can remain unchanged.

The current classifier cannot universally identify that transitive change.

For learned F3, introduce a small header-only relational encoder before validity prediction. Two rounds of message passing over publicly encoded premise and clause relationships are sufficient for the initial depth-two diagnostic.

## 1.5 P0-3 — F3 requires an explicit NULL action

This is the strongest hidden architectural defect.

Consider the existing aliasing benchmark:

$$
C=A\lor B
$$

versus

$$
C=A\land B,
$$

with $A$ revoked and $B$ alive.

In the first world, the reader should return $C$. In the second, it should abstain.

Yet the current hard reader may retrieve $B$ in the second world and expose a single uniformly random payload with the same canonical role as $C$.

The isolated decoder can receive statistically indistinguishable inputs requiring different answers.

This is an actual instance of your old-interface impossibility principle.

**Add an explicit NULL candidate before payload retrieval.**

$$
P(j\mid q,H)=
\operatorname{softmax}(s_1,\ldots,s_K,s_{\varnothing}).
$$

When NULL wins, consume zero historical payloads and expose a learned NO_SUPPORT representation. Train unsupported worlds with explicit NULL supervision.

For typed F3, apply the requested scope and entity constraints in addition to grounded eligibility. The presence of some other valid record must never force an unrelated value read.

---

# 2. Copy bottleneck — B1, B2 or B3?

**Select B1 plus targeted interface repairs immediately. Defer alphabet reduction and additional cross-attention layers.**

| Intervention | Week-1b decision |
| --- | --- |
| Short independent synthetic rows | Mandatory |
| Remove random historical NTP | Mandatory |
| Separate copy learning from routing success | **Mandatory** |
| Correct learned validity targets | Mandatory |
| Explicit NULL route | Mandatory |
| Preserve four-digit base-240 alphabet | Yes |
| Add explicit copy-position bias | Conditional rescue |
| Second cross-attention layer | Defer |
| Smaller alphabet curriculum | Defer |

Four-digit base-240 copying is a plausible target at 60M parameters and 512–1,024 updates. Its exact sample requirement remains empirical.

The model needs to learn a reusable positional operation,

$$
y_j=x_j,\qquad j=0,1,2,3,
$$

rather than memorize $240^4=3.318\times10^9$ codes.

I found no obvious off-by-one error in the shifted answer serialization or cross-attention insertion. However, the current value attention lacks an explicit relative position bias between retrieved payload digits and output positions.

If oracle copying remains weak after the repaired pilot, my first B3 modification would be

$$
s_{ji}^{(h)}
=
\frac{q_j^{(h)\top}k_i^{(h)}}{\sqrt{d_h}}
+b_{j-i}^{(h)}.
$$

This requires only seven relative-offset parameters per head for four-digit payloads, or 56 parameters across eight heads.

It directly tests positional alignment without introducing a second reader or hard-coded digit copying.

A smaller-alphabet curriculum would remain scientifically legitimate with disjoint final base-240 evaluation. I would reserve it for a subsequent rescue because it introduces an additional curriculum confound.

---

# 3. Locked Week-1b three-arm pilot

## 3.1 Execution contract

YAML

`experiment: meis_v5_week1b_copy_route_repair
status: DESIGN_APPROVED_ONLY

parent_commit: a2324efde8e9a541db9dabda5ec31f488c65c6f6

arms:
  - full_causal
  - direct_ptr
  - c4_rtr

seed: 501
initialization: fresh_from_scratch
reuse_week1a_weights: false

hardware:
  primary: jtl110gpu
  excluded: [node007]
  precision: bf16
  independent_single_gpu_jobs: true
  total_gpu_hour_cap: 3.0
  training_gpu_hour_cap: 2.25
  evaluation_and_overhead_gpu_hours: 0.75
  peak_vram_gib: 10.8

model:
  inherit_week1a_backbone: true
  encoder_layers: 4
  upper_layers: 12
  d_model: 512
  chunk_size: 64
  sliding_window: 256
  cross_attention_after_layer: 12
  payload_budget: 1
  additional_cross_attention_layers: 0

training:
  updates: 512
  optimizer: AdamW
  lr: 0.0006
  min_lr: 0.00006
  warmup_updates: 32
  schedule: cosine
  betas: [0.9, 0.95]
  weight_decay: 0.1
  gradient_clip: 1.0

per_update:
  fineweb_sequences: 1
  fineweb_sequence_length: 4096
  f1_standard_worlds: 16
  f1_isolated_worlds: 8
  f2_worlds: 32
  f3_worlds: 16

f1:
  standard_depths: [1, 2]
  standard_counterbalance_block: 128
  isolated_alphabet: 16
  isolated_records: 16
  train_depth_3_4: false

f2:
  alphabet: 240
  digits: 4
  M1: 12
  M2: 8
  M3: 4
  M4: 4
  M5: 4
  M6: 0
  M7: 0

f3:
  typed_per_update: 8
  learned_per_update: 8
  cases_per_tier: 8
  cycle_all_legal_steps: true
  separate_ground_truth_labels: true
  explicit_null_action: true

loss:
  text: 0.25
  synthetic_ntp: 0.0
  answer: 0.45
  route: 0.20
  validity: 0.10
  counterfactual: 0.0

evaluation:
  development_updates: [64, 128, 256, 512]
  development_families: 128
  development_seed: 202702
  final_selector: update_512
  preserve_week1a_eval_results: true
  run_16k_32k_sweeps: false

governance:
  full_matrix: HOLD
  regime_m: HOLD
  paper: OFF`

Do not include C2 in this pilot. Its current coverage limitation is already sufficiently understood for the pipeline-repair decision.

## 3.2 Packing and data contract

Use seq_len=None for synthetic data construction. Batch independent worlds of similar lengths, with right-padding only to the maximum length within each microbatch.

| Batch type | Rows/update | Actual sequence length |
| --- | --- | --- |
| FineWeb | 1 | 4,096 |
| F1 standard | 16 | 273 |
| F1 isolated | 8 | 100 |
| F2 M1 | 12 | 17 |
| F2 M2 | 8 | 26 |
| F2 M3–M5 | 12 | 152 |
| F3 | 16 | ≤70 |

Use microbatches of up to eight synthetic rows. Preserve independent memory objects, query boundaries, record indices and causal masks per row.

Do not concatenate several memory worlds into the existing single-memory BatchSample implementation merely by changing doc_ids.

Tensorize the differentiable routing and value operations. A Python loop invoking the complete existing training function independently for 72 rows per update would jeopardize the budget.

### Exposure improvement

| Quantity | Week-1a | Week-1b |
| --- | --- | --- |
| Synthetic worlds | 2,560 | **36,864** |
| Four-digit code worlds | 1,920 | **24,576** |
| Four-digit answer symbols | 7,680 | **98,304** |
| Total answer labels | 8,320 | **110,592** |
| Learned F3 worlds | 0 | **4,096** |
| Isolated F1 worlds | 0 | **4,096** |
| Average four-digit exposures/symbol | 32 | **409.6** |

This provides 12.8 times the four-digit copy supervision while reducing the unpadded main-stream token budget to at most approximately 6.46M tokens per arm.

The pilot deliberately reduces natural-text exposure. Its purpose is mechanism recovery, so Week-1a and Week-1b PPL differences cannot be interpreted as a matched LM comparison.

## 3.3 The critical training change — separate address learning from value learning

The existing force_expansion flag does not force the correct payload into the reader. The [implementation](https://github.com/erzhu419/MEIS/blob/a2324efde8e9a541db9dabda5ec31f488c65c6f6/meis_v5/arms.py#L585-L606) already expands the registered header budgets during all updates.

Implement the following supervised decomposition for the memory-reader arms.

$$
\begin{aligned}
\mathcal L_{\rm answer}^{\rm train}
&=-\log P_\theta(y\mid q,V_{j^*}),\\
\mathcal L_{\rm route}
&=\operatorname{mean}\left(
\mathcal L_{\rm bind},
\mathcal L_{\rm bucket},
\mathcal L_{\rm terminal}
\right).
\end{aligned}
$$

Only average applicable stages, with fixed independent denominators.

Python

`route = router(query, public_headers)

# Train router on the natural candidate structure.
loss_route = supervised_route_loss(
    route,
    gold_binding,
    gold_bucket,
    gold_terminal,
    supervise_fine_on_gold_bucket=True,
)

# Training-only teacher-routed copy supervision.
if supported:
    values = encode_authorized_record(gold_terminal)
else:
    values = learned_null_representation()

loss_answer = decoder_ce(query, values, gold_answer)`

Keep teacher-routed value supervision throughout this pilot. Log natural-route performance independently.

The essential constraints are:

- Route computation never receives gold answer symbols.
- Gold routing is restricted to the training copy objective and named oracle diagnostics.
- Natural inference uses the predicted route exclusively.
- Both reader arms receive identical training assistance.
- The full causal baseline receives its ordinary serialized context and answer supervision.
- F2 is treated as a direct key-resolution task. Suppress artificial binding CE when the task has no genuine intermediate binding.
- Unsupported F3 worlds receive a supervised NULL target.

This experiment operationalizes a clean decomposition:

$$
\text{Learn to resolve}
\quad+\quad
\text{Learn to copy}
\quad\longrightarrow\quad
\text{Test their composition}.
$$

It avoids punishing a correct copying operation for the router's unrelated mistake.

---

## 3.4 Budget enforcement

The three corresponding Week-1a slots consumed approximately

$$
\frac{403+2575+2532}{3600}
=1.531\text{ GPU-h}.
$$

The proposed pilot allows 2.25 GPU-hours of training.

For three arms and 512 updates, the maximum average training time is

$$
\boxed{
\frac{8100}{3\cdot512}
=5.273\text{ seconds/update}.
}
$$

This is a budget limit rather than a throughput prediction.

Run the first 96 updates as a charged, resumable canary. Use the final 32 updates to forecast remaining expenditure.

$$
H_{\rm forecast}
=
H_{\rm spent}
+
\frac{416\sum_i t_{i,75}}{3600}
+
H_{\rm remaining\ overhead}.
$$

If the forecast exceeds 3 GPU-hours, stop and optimize batching. Do not silently reduce the number of arms, change the curriculum or extend the cap.

Count actual GPU allocation time, including evaluation and failed attempts.

---

# 4. Go/no-go decisions and governance

## 4.1 Mandatory CPU checks before the pilot

| Check | Requirement |
| --- | --- |
| Packed versus independent execution | Matching valid-position logits and gradients within declared precision tolerance |
| Answer supervision | Exactly 216 labels/update |
| World isolation | Other-row payload edits produce zero cross-row influence |
| Correct-bucket auxiliary CE | Nonzero fine-address gradients even when the natural bucket misses |
| Learned F3 labels | Both positive and negative labels present, independent of permission masks |
| F3 aliasing pair | Supported and unsupported worlds can produce distinct reader inputs through NULL |
| Oracle isolation | Removing gold metadata leaves natural inference unchanged |
| Copy alignment | Four answer positions correspond to the intended shifted targets |

## 4.2 Locked pilot graduation gates

Evaluate on 128 independent development families at update 512. Preserve the original benchmark results and reserve fresh confirmation families for subsequent experiments.

| Gate | Requirement |
| --- | --- |
| P1 — Basic copying | All three arms achieve F2 M1 ≥80% EM |
| P2 — Isolated value reader | Both reader arms achieve oracle-route F2 M4 ≥90% EM |
| P3 — End-to-end routing | C4 achieves F1 standard and reordered ≥50% EM |
| P4 — Adaptive mechanism | C4 isolated-access EM ≥70%, with ≥20 pp loss under no_binding |
| P5 — Validity interface | Typed closure exact, zero verified stale exposures, ≥90% balanced supported/unsupported decision accuracy |
| P6 — Learned revision | ≥75% event-level balanced accuracy, with separate survival, revocation and restoration metrics |
| P7 — Integrity and systems | G0/G1 pass, peak <10.8 GiB, total ≤3 GPU-h |

I would **remove your proposed requirement that full_causal must achieve F1 standard ≥50%**.

Its M1 accuracy establishes whether ordinary copy induction works. Requiring it to solve multi-hop binding before permitting a comparison risks suppressing precisely the architectural advantage C4 is intended to demonstrate.

Also, distinguish F3 event accuracy from whole-family exact accuracy. The existing [evaluator](https://github.com/erzhu419/MEIS/blob/a2324efde8e9a541db9dabda5ec31f488c65c6f6/meis_v5/eval_regime_s.py#L434-L493) requires all 21 decisions within a family to succeed.

Even independent 95% event accuracy would imply only

$$
0.95^{21}=34.1\%
$$

whole-family accuracy. Retain both metrics, with the original joint metric unchanged for confirmation.

## 4.3 Failure-contingent next action

| Pilot outcome | Decision |
| --- | --- |
| All arms still fail M1 | Activate B2 staged alphabet curriculum |
| Full succeeds, reader oracle fails | Activate B3 relative-position copy bias |
| Oracle copying succeeds, C4 F1 fails | Repair conditional routing and bucket representation |
| C4 F1 succeeds, no_binding barely matters | Investigate addressing shortcuts |
| Typed F3 succeeds, learned F3 fails | Improve header-level dependency processing |
| All pilot gates pass | Approve preparation of a matched Week-1b confirmation matrix |

The three-arm pilot cannot adjudicate G4 against the differential and ordinary sparse controls. That comparison remains pending until those arms return.

---

# Final decision

The most encouraging result from Week-1a is that **the learning process has already separated binding selection from payload copying**. C2's high binding accuracy and C4's partial routing signal make this experimentally actionable.

The next experiment should exploit that separation instead of asking both mechanisms to emerge simultaneously from unreliable joint supervision.

| Decision | Status |
| --- | --- |
| Week-1a historical results | Preserve unchanged |
| C4 flagship | **RETAIN** |
| B1 repair | **APPROVE** |
| F3 validity and NULL repairs | **MANDATORY** |
| Base-240 four-digit task | **PRESERVE** |
| Three-arm pilot | **APPROVE DESIGN, ≤3 GPU-h** |
| Full twelve-slot rerun | **HOLD pending pilot** |
| Regime M | **HOLD** |
| Paper writing | **OFF** |

Regime M remains closed until the repaired experiments clear G3–G5 and F1–F3, followed by appropriate G7 confirmation.

No GPU execution or repository modifications were performed during this review.

ChatGPT 可能会出错。请核查重要信息。
