05_plan_fidelity_and_integrity_audit(20261227-115910).md文档

Please respond strictly in **English**.

**Turn-5 Milestone Review — Stage 4B Decisive 4K Results + Portable Triton Acceleration & Cluster Readiness**

- **Repository / Branch / Pushed HEAD**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv` · pushed HEAD `6c9a17b07e7a951b4ddcac7fc6c40929b2b99d6c` (Stage 4B archived ledgers at `66dc685328fc30354194defb3c476975a67b9065`, frozen `remapkv/phase2_benchmark.py` SHA-256 unchanged `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`, 355/355 local CUDA pytest + 105/105 remote CUDA pytest PASS across all 3 cluster GPU servers).
- **Attached Dossier**: `workflow/03_diagnosis/batch_003_stage4b/05_plan_fidelity_and_integrity_audit.md` (exact Turn-4 fidelity matrix, full 15-run Stage 4B primary/contention/interchange/nuisance/plateau table, cross-cluster Triton speedup benchmarks, and 5 decision questions).

### Headline Summary of Stage 4B (`66dc685`, 1,024 fresh 4K pairs/arm, matched `initial_state_sha256`, Stage C1B `100%` remote / `99.61%` local):
1. **`matched_eta0` (C1B, η=0)**: **`A4 = 79.79%`** vs `A7 63.57%` (`+16.21 pp`), `A3 57.81%` (`+21.97 pp`), `A2 30.18%` (`+49.61 pp`), `A0 0.00%`.
2. **`matched_eta1` (C1B, η=1, ALL arms 99.9–100.0% local probe)**: **`A4 = 75.29%`** (`P(Y|H)=100.0%`, `loc=100%/100%`, `loc_flip=0.0%`, `post_loc=100%`, `D_loc_swap=0.0073`, `nuisance=0.05/seq`) vs `A3 56.93%` (`+18.36 pp`), `A7 33.11%` (`+42.19 pp`, `I(A4 vs A7) = +25.98 pp`), `A2 27.05%` (`+48.24 pp`), `A0 0.00%`.
3. **`original_standard` (C1, no local probe)**: **`A4 = 85.45%`** vs `A3 81.54%` (`+3.91 pp`), `A2 74.22%` (`+11.23 pp`), `A7 71.00%` (`+14.45 pp`), with `-21.8%` lower `D_collateral` (`0.273 vs 0.349`), `+11.0 pp` on `modality_only` (`92.2% vs 81.2%`), and `swap_post_fork_kv` `local_output_l2_diff = 0.0000` (vs `0.35–2.75` for `A2/A3/A7`).
4. **Compute Breakthrough**: Symmetric IEEE-FP32 Triton fused scans (`40/40` `allow_tf32=False`, loss diff `0.0`, max grad diff `4.77e-7`) cut 4K `B=4` `A4` training `5.3×–8.3×` (`31.2 ms/step` on RTX 3080 Ti = 62s/2k) and 16K `B=1` `A4` training **`81×–131×`** (`62–89 ms/step`, `713 MiB` peak VRAM), unlocking a 7-GPU `scheduler.py` cluster (`4× RTX 3080 Ti` + `2× RTX 2080` + `1× RTX 4060`).

### Requested Decisions
Please give a direct **GO / CONDITIONAL GO / STOP** verdict on launching the **3-seed 4K pilot** and address the 5 questions in Section 5 of the attached dossier:
1. Stage 4B clearance of the Turn-4 kill-switch;
2. Convergence step budget (`steps=3000` vs `2000`) and arm set (`A0, A1, A2, A3, A4, A7` vs 5-arm);
3. Framing and any needed ablation for the `matched_eta0` vs `original_standard` structural residual-contention effect (`reader.local` `0.15×` vs `1.0×` LR);
4. Confirming homogeneous `4× RTX 3080 Ti` placement at `B=4` (or `B=2`) across **both** 4K and 16K confirmation;
5. ≥2 concrete next-step paths and any remaining reviewer attack vectors to close before 5-seed confirmation.

# Turn-5 Adversarial Ruling — ReMapKV Stage 4B

**VERDICT: CONDITIONAL GO — authorize the three-seed 4K pilot after two small harness corrections. HOLD formal five-seed confirmation.**

I verified the attached dossier against pushed HEAD [6c9a17b](https://github.com/erzhu419/MEIS/commit/6c9a17b07e7a951b4ddcac7fc6c40929b2b99d6c), inspected the implementation and test changes, reconstructed the paired outcomes from all three [archived Stage 4B ledgers](https://github.com/erzhu419/MEIS/tree/66dc685328fc30354194defb3c476975a67b9065/remapkv/runs/phase2_gate2/turn4_stage4b), and independently reproduced the frozen benchmark SHA-256.

I also executed the manifest generator and the statistical decision logic locally. I did not rerun CUDA training or independently reproduce the remote hardware timings.

**Stage 4B establishes a credible architectural advantage worth scaling. However, its strongest mechanistic interpretation is currently contradicted by the matched interaction experiment.**

---

# Q1. Has Stage 4B cleared the Turn-4 kill-switch?

## Yes for continued investment. No for formal Gate 2 clearance.

I reconstructed the paired discordant outcomes directly from the archived Boolean arrays.

| Condition | A4 | A3 | A4-only wins | A3-only wins | Δ accuracy | Exploratory paired 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Original standard | 85.45% | 81.54% | 114 | 74 | **+3.91 pp** | [+1.29, +6.52] |
| Matched η0 | 79.79% | 57.81% | 282 | 57 | **+21.97 pp** | [+18.71, +25.23] |
| Matched η1 | 75.29% | 56.93% | 292 | 104 | **+18.36 pp** | [+14.72, +22.00] |

These intervals use paired normal approximations conditional on the trained checkpoints. They quantify evaluation uncertainty only. Training-seed uncertainty remains completely unmeasured.

Three conclusions follow.

1. **The A4–A3 separation is sufficiently large to justify replication.** The previous architectural-equivalence early-stop condition clearly did not fire.
2. Original standard still misses the locked +5 pp threshold. Its current interval includes effects above and below that threshold.
3. The η1 advantage is overwhelmingly attributable to routing. A4 obtains 771 paired page hits and 771 successful copies. A3 obtains 584 hits and 583 successful copies.

The third finding is particularly valuable. The reader-copy bottleneck has largely disappeared from the decisive A3/A4 comparison.

### The critical negative result

The matched intervention gives the following exact effects.

| Arm | η0 → η1 accuracy change | A4 interaction against arm |
| --- | --- | --- |
| A2 | −3.13 pp | −1.37 pp |
| A3 | −0.88 pp | **−3.61 pp** |
| A4 | −4.49 pp | — |
| A7 | −30.47 pp | **+25.98 pp** |

For A3,

$$
I_{4,3}
=
(75.29-56.93)-(79.79-57.81)
=-3.61\text{ pp}.
$$

The paired, checkpoint-conditional exploratory interval is approximately $[-8.26,+1.03]$ pp.

**Adding active local supervision does not increase A4's observed advantage over A3.** The positive interaction is specific to A7.

This weakens your proposed explanation involving active multitask contention. It leaves open a potentially more interesting explanation involving robustness to pretrained contextual representations.

### One further mechanistic correction

Under η1, the actual state-swap local results are:

| Metric | A3 | A4 |
| --- | --- | --- |
| Local accuracy after swap | 99.951% | 100% |
| Local prediction flips | 1/2,048 | 0/2,048 |
| Local KL after swap | **0.00293** | 0.00730 |

A4 preserves discrete accuracy perfectly, while A3 has smaller local distributional displacement.

You cannot currently claim superior downstream local preservation over A3. You can claim exact architectural isolation of the pre-fusion local branch and substantially better remote accuracy at practically identical local accuracy.

That is already a defensible result.

---

# Q2. Convergence budget and arm selection

## Ruling — 3,000 fresh cosine steps, B=4, all six arms.

### The convergence claim needs correction

I checked the actual plateau flags in every ledger.

**All 12 serial runs fail the predefined two-interval plateau test.** Moreover, η1 A2 and A3 also fail the final interval itself.

| Condition | A2 final interval | A3 final interval | A4 final interval |
| --- | --- | --- | --- |
| Standard | +0.20 pp | +0.39 pp | +0.20 pp |
| η0 | +0.78 pp | +1.95 pp | −0.20 pp |
| η1 | **+2.15 pp** | **+2.15 pp** | +1.17 pp |

The η1 development trajectory gives an additional warning.

| Step | A3 | A4 | A4 advantage |
| --- | --- | --- | --- |
| 1,000 | 20.12% | 47.46% | +27.34 pp |
| 1,500 | 50.20% | 72.66% | +22.46 pp |
| 1,750 | 55.27% | 75.20% | +19.92 pp |
| 2,000 | 57.42% | 76.37% | +18.95 pp |

A3 is catching up. You need to determine how much of the remaining gap reflects optimization speed.

### Locked pilot specification

| Parameter | Recommendation |
| --- | --- |
| Arms | A0, A1, A2, A3, A4, A7 |
| Main conditions | standard_revision C1 and residual_contention C1B η1 |
| Steps | **3,000 fresh cosine** |
| Training batch | 4 pairs |
| Learning rate | 0.003 |
| Reader LR multiplier | 0.15 |
| Routing | Hard K=1 throughout |
| Read normalization | Disabled |
| Admission | Full-width |
| Auxiliary objectives | Existing Path C, unchanged |
| Pilot seeds | 11, 12, 13 |
| Development checkpoints | 500, 1,000, 1,500, 2,000, 2,500, 2,750, 3,000 |
| Development panel | Fixed 1,024 independent pairs |
| Final evaluation | 2,048 fresh pairs per seed |
| Stress slices | Prefer 256 pairs each |

Retain the existing plateau criterion of less than 2 pp accuracy movement and less than 0.05 route-CE movement in **both** final intervals. Report the stricter 1 pp criterion as an additional diagnostic.

Three thousand steps provide a fair fixed-budget comparison. They cannot guarantee convergence. If the strongest competitor remains materially improving, run a symmetric 4,500-step sensitivity experiment before making an asymptotic superiority claim.

### Why include A1?

A1 tests whether recurrent memory merely needs to supplement the sparse-attention output. It is an important architectural negative control because it lacks a recurrent value-to-address path.

At your new compute budget, omitting A1 saves little and invites an avoidable reviewer objection.

Keep A0/A1 outside the eligible serial competitor set. Extend the C1B transfer diagnostics to A1 because _TRANSFER_ARMS currently excludes it.

### P0-PILOT-01 — The cluster runner currently cannot establish convergence

The production [run_arm()](https://github.com/erzhu419/MEIS/blob/6c9a17b07e7a951b4ddcac7fc6c40929b2b99d6c/remapkv/phase2_experiment.py#L999-L1047) calls train() without the Stage 4B development callback.

It also omits the full initialization hash, development history and nuisance-write measurements.

Wire the existing callback into the sharded runner and preserve the panel across checkpoint recovery. Retain the production paired_outcomes encoding required by the merger.

**Fix this before submitting the pilot.** Otherwise, the 3,000-step experiment cannot answer its principal convergence question.

---

# Q3. Structural residual contention versus C1B optimization artifacts

## Ruling — Report both regimes. Require the LR ablation. Withhold the structural causal claim.

Your proposed explanation is plausible, but the current comparison changes considerably more than the local learning rate.

The [C1B implementation](https://github.com/erzhu419/MEIS/blob/6c9a17b07e7a951b4ddcac7fc6c40929b2b99d6c/remapkv/phase2_experiment.py#L1189-L1280) introduces:

- 2,400 reader-pretraining steps versus 240 for C1.
- Local classification supervision.
- Target-class attention alignment.
- Joint post-fusion payload-copy supervision.
- Embedding perturbations with standard deviation 0.2.
- Different transferred embeddings, projections and fusion parameters.
- Additional local optimizer protection.
- Different tagged inputs and RNG consumption relative to standard.

Furthermore, **every η0 arm has already lost meaningful local classification by development step 500**.

Therefore, the existing evidence supports sensitivity to the jointly calibrated initialization. It does not establish sustained interference with an active local consumer.

## 3.1 Minimum mandatory ablation

Run the following four-cell experiment on identical tagged inputs with η=0.

| Cell | Initialization | reader.local LR | Purpose |
| --- | --- | --- | --- |
| B1 | C1 | 1.0× | Tagged-input reference |
| B2 | C1 | 0.15× | LR-only effect |
| B3 | C1B | 1.0× | Calibration effect without local LR protection |
| B4 | C1B | 0.15× | Existing matched η0 recipe |

Keep the remaining reader parameters at their existing LR multipliers.

Start with A3 and A4. Include A2 as a diagnostic if inexpensive. Run 3,000 steps with the same three pilot seeds if the mechanism will be a central paper claim.

The current [_train_optimizer()](https://github.com/erzhu419/MEIS/blob/6c9a17b07e7a951b4ddcac7fc6c40929b2b99d6c/remapkv/phase2_experiment.py#L327-L343) couples calibrate_local to the local LR group. Introduce an independent local_lr_scale argument and include it in shard identity, resume validation, output naming and load_prior().

Interpret the result conservatively.

| Observation | Interpretation |
| --- | --- |
| A3 recovers most of the gap in B3 | LR protection substantially explains the advantage |
| B3 and B4 retain a large gap | Joint calibration is a meaningful moderator |
| B1 and B2 also exhibit a large gap | Tagged-input distribution or optimization effects require investigation |
| Gap disappears with longer training | Sample-efficiency or convergence-speed contribution |

## 3.2 The strongest mechanistic ablation — A3 with isolated local QKV

This is the experiment I would prioritize for a NeurIPS-level mechanism claim.

Define

$$
z_0=N(F(x)),\qquad
z_\delta=N(F(x+\delta)).
$$

Construct a diagnostic A3 variant with the following pathways.

| Component | Original A3 | Diagnostic A3 |
| --- | --- | --- |
| Remote query | $W_Qz_\delta$ | $W_Qz_\delta$ |
| Local Q/K/V | From $z_\delta$ | From $z_0$ |
| Residual and archive | Original | Unchanged |
| Memory and lexical objective | Original | Unchanged |

Retrain under matched C1B conditions.

If isolating local QKV closes most of the A3–A4 gap, the residual-interference explanation acquires substantially stronger causal support.

If the gap persists, investigate the remote-query transformation itself.

The extra FFN evaluation makes this an explanatory control, excluded from efficiency comparisons.

## 3.3 One overlooked optimization confound

Your [value-to-address auxiliary objective](https://github.com/erzhu419/MEIS/blob/6c9a17b07e7a951b4ddcac7fc6c40929b2b99d6c/remapkv/phase2_experiment.py#L122-L134) gives A4 a direct projected direction, whereas A3 traverses its FFN, normalization and remote-query projection.

For A3, defining

$$
F_Q(x)=W_QN(F(x)),
$$

the actual induced query displacement is

$$
F_Q(x+\delta)-F_Q(x).
$$

The current auxiliary instead evaluates $F_Q(\delta)$. These expressions generally differ.

C1B changes the surrounding representation geometry, potentially making this approximation substantially worse.

Before confirmation, run a diagnostic using the centered displacement for residual arms at an observed query context, preserving the same lexical labels and negative sets. This is a serious alternative explanation for A4's advantage.

---

# Q4. Homogeneous cluster placement and confirmation batch size

## Ruling — Prefer B=4 at both lengths on the four RTX 3080 Ti cards.

Use B=2 at both lengths only if a representative 16K preflight establishes that B=4 is impractical.

The current [load_prior()](https://github.com/erzhu419/MEIS/blob/6c9a17b07e7a951b4ddcac7fc6c40929b2b99d6c/remapkv/phase2_experiment.py#L1777-L1824) correctly requires matching batch size, step count, training protocol, hardware and reader evidence.

Preserve these checks.

### The 16K capacity claim remains unverified

The [speed benchmark](https://github.com/erzhu419/MEIS/blob/6c9a17b07e7a951b4ddcac7fc6c40929b2b99d6c/remapkv/scripts/bench_triton_speedup.py#L47-L102) uses fresh model weights, prebuilt primary batches, B=1 at 16K and five timed training steps by default.

Its 713 MiB result excludes substantial parts of the experimental workflow.

Before locking confirmation, run one end-to-end 16K preflight for every serial arm on both 3080 Ti hosts.

Require:

- B=4 with the actual training mixture, including four-query global examples.
- Forward, backward, optimizer, checkpoint and resume.
- Primary evaluation, state swaps, stress evaluation and decode profiling.
- Peak allocated and reserved memory recorded, preferably below 85% of physical VRAM.
- Verification that the requested fused backend actually executed.

The Triton speedups are valuable systems engineering results. They include removing reference checkpoint recomputation at 16K. They do not establish an A4 inference-efficiency advantage.

### Exact cluster allocation

| Experiment | Seeds | Main arms | Shards |
| --- | --- | --- | --- |
| 4K pilot | 11–13 | 6 × 2 regimes | 36 |
| 4K confirmation | 21–25 | 6 × 2 regimes | 60 |
| 16K confirmation | 21–25 | 6 × 2 regimes | 60 |

I dry-ran the current manifest generator with these settings and verified unique destinations for all 36/60/60 jobs.

The [manifest defaults](https://github.com/erzhu419/MEIS/blob/6c9a17b07e7a951b4ddcac7fc6c40929b2b99d6c/remapkv/scripts/build_pilot_manifest.py#L39-L81) would otherwise reuse seed 0, overlap pilot and confirmation seeds, omit A1, mix GPU families and select B=1 for confirmation.

Use explicit overrides.

Bash

`python3 remapkv/scripts/build_pilot_manifest.py \
  --pilot \
  --seq-len 4096 \
  --arms A0,A1,A2,A3,A4,A7 \
  --seeds 11,12,13 \
  --nodes jtl110gpu2,jtl110gpu \
  --steps 3000 \
  --batch-size 4 \
  --eval-pairs 2048 \
  --out pilot_4k.jsonl`

This command generates the manifest only. Apply the development-panel correction before execution.

The seed-modulo-node policy assigns 36 versus 24 confirmation jobs to the two hosts. At your projected 3–5 minutes per job, the more heavily loaded host requires approximately 54–90 minutes for 16K alone. Budget accordingly.

---

# Q5. Remaining reviewer attacks and next-step paths

## P0-CONFIRM-01 — Chance-level local performance can still produce a confirmed pass

I independently executed the pinned gate2() function using a synthetic five-seed, two-length fixture with 2,048 paired outcomes per run.

Every serial arm had local accuracy exactly $1/64$ in both worlds. A4 achieved 1,650 paired successes against 1,450 for each competitor, with matched budgets.

The actual result was:

纯文本

`GATE2_CONFIRMED_PASS
local_noninferiority = True`

The [decision function](https://github.com/erzhu419/MEIS/blob/6c9a17b07e7a951b4ddcac7fc6c40929b2b99d6c/remapkv/phase2_experiment.py#L891-L934) checks relative local performance only.

Add an explicit contention-validity condition before confirmation.

$$
\begin{aligned}
\mathrm{Valid}_{\mathrm{cont}}
={}&[\eta=1]\land[\mathrm{C1B}]\\
&\land
\left[
\min_{a,s,w}A_{\mathrm{local}}(a,s,w)\ge0.90
\right].
\end{aligned}
$$

Apply this to the eligible serial arms and retain the existing one-point relative noninferiority requirement.

Failure of the absolute floor should produce HOLD_INVALID_CONTENTION. Make η0 explicitly diagnostic-only.

This counterexample exposes a decision-logic weakness. It does not invalidate your actual η1 results.

## Additional issues to close

| Priority | Reviewer attack | Required action |
| --- | --- | --- |
| P1 | Triton numerical equivalence at initialization may fail after optimization | Compare reference and fused outputs, gates, gradients and selected pages at trained checkpoints |
| P1 | Automatic backend fallback changes execution after restart | Record actual backend by family and shape, including fallback status |
| P1 | LR calibration inadvertently favors A4 | Complete the four-cell diagnostic |
| P1 | Deadzone novelty remains bundled with editable-memory changes | Add A2 with matched deadzone admission if selective writing becomes a central claim |
| P1 | Favorable regime selected after observing results | Freeze standard as original primary and η1 as a separately declared conditional hypothesis |
| P1 | Failed reader warmups induce seed-selection bias | Predeclare seeds and retain all calibration failures |
| P1 | Global-rule failure represented as guaranteed Stage 2 headroom | Report the failure without attributing it to insufficient memory shells |

I also found that the committed [cluster re-audit](https://github.com/erzhu419/MEIS/blob/6c9a17b07e7a951b4ddcac7fc6c40929b2b99d6c/workflow/03_diagnosis/batch_003_stage4b/37_perf_cluster_reaudit_report.md) ends in FAIL. The two specific P0 examples have corresponding repairs in the pushed implementation. Obtain a clean post-repair audit record before formal confirmation. Make collateral marginals mandatory and validate both bounds of the joint probability,

$$
\max(0,p_c+p_r-1)\le p_{\mathrm{paired}}\le\min(p_c,p_r).
$$

### Global-rule reality check

All 15 runs have **0/64 all_payloads_both_worlds on global_rule_compatible**.

The reported 0–8% individual-target performance understates the compositional failure.

This remains an unresolved scientific capability. Additional timescales may help, but inadequate rule representation and training supervision remain equally viable explanations.

---

## Recommended next-step paths

### Path A — Establish the original architectural advantage

**Highest priority.**

1. Repair pilot development logging and confirmation eligibility.
2. Launch the six-arm, three-seed, 3,000-step pilot.
3. Run matched η0 on A2/A3/A4/A7 alongside the primary experiment.
4. Complete the B=4 16K preflight.
5. Proceed to independent five-seed confirmation if the quality advantage remains credible.

Preserve the original +5 pp threshold, positive paired seed-level confidence bound, ≤2 pp collateral degradation, matched resources and same-route requirement across both lengths.

### Path B — Establish conditional robustness under a jointly calibrated reader

Pursue this if standard remains around +2–4 pp while η1 retains a substantial advantage.

1. Complete the initialization × local-LR factorial.
2. Run the isolated-local-QKV A3 diagnostic.
3. Test centered residual lexical alignment.
4. Replicate the conditional advantage on independently registered seeds.

The defensible thesis would be:

> Dedicated address revision improves remote retrieval robustness when recurrent memory must integrate with an independently calibrated contextual reader.

This claim does not require a positive local-supervision interaction. It requires evidence that the advantage survives fair optimization and representation controls.

A successful conditional result would support a narrower paper. It must not retrospectively convert a failed original-standard endpoint into an unconditional Gate 2 victory.

---

# Final authorization

| Milestone | Verdict |
| --- | --- |
| Stage 4B scientific continuation | **GO** |
| Portable Triton acceleration for pilot | **GO with backend logging** |
| Three-seed 4K pilot | **CONDITIONAL GO** |
| 3,000-step fresh cosine schedule | **GO** |
| Six-arm coverage including A1 | **GO** |
| C1B local-LR ablation | **Required for mechanism claim** |
| Homogeneous RTX 3080 Ti confirmation, B=4 | **CONDITIONAL GO after preflight** |
| Formal five-seed confirmation | **HOLD pending pilot and decision-logic repair** |
| Gate 3 / second concentric shell | **HOLD** |
| Regime 2 pretrained adaptation | **HOLD** |

**My strategic assessment has improved since Turn 4.** A4 now demonstrates substantial paired routing gains against a parameter-matched residual implementation with identical initialization and successful local-task learning. That is the first genuinely persuasive positive result for the dedicated transport architecture.

The next decisive question is whether A3 catches up under longer training and fairer adaptation of the calibrated reader. Your new compute capacity makes that falsification experiment inexpensive. Run it before investing further architectural complexity.

ChatGPT 可能会出错。请核查重要信息。
