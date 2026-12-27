05_plan_fidelity_and_integrity_audit(20261227-145344).md文档01_codex_forensic_audit.md文档

Please respond strictly in **English**.

**Turn-6 Milestone Review — Complete 90-Shard Turn-5 4K + 16K Pilot & Mechanistic Ablation Results + Independent Tier-1 Codex Forensic Audit**

- **Repository / Branch / Pushed HEAD**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv` · pushed HEAD `534f19cdfea78f80d54723f393537bdb5232516c` (90-run archive sealed at `055ad3cf3c543d80626abd1010dfaa94244d666e`; frozen `remapkv/phase2_benchmark.py` SHA-256 unchanged `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`; zero diff in frozen MEIS v1 dirs; `398/398` local CUDA pytest + `10/10` remote Triton 3.1.0 pytest PASS).
- **Attached Documents**:
  1. `05_plan_fidelity_and_integrity_audit.md` — full Turn-5 fidelity matrix, complete 4K + 16K 3-seed pilot & 30-shard mechanistic ablation tables, all 8 transparent audit caveats, and 4 decision questions.
  2. `01_codex_forensic_audit.md` — independent read-only `gpt-6.3-astra @ ultra` Tier-1 forensic audit across all 90 shards / 10 merged ledgers (`P0 = 0`, 100% ledger reconciliation, 270,000 training steps, 184,320 decoded outcomes, `0/90` Triton fallbacks; both minor P1s `P1-01` & `P1-02` subsequently closed on `534f19c`).

### Headline Delta Since Turn-5 (`seeds 11, 12, 13`, `3,000` fresh cosine steps, `B=4`, `2,048` fresh pairs/seed, `0` fallbacks):
1. **4K 3-Seed Pilot (`36/36` shards)**:
   - `standard_revision` (`C1, η=0`): **`A4 = 96.09%`** vs `A3 94.08%` (`+2.02 pp`, `[+1.21, +2.83]`), `A2 92.46%` (`+3.63 pp`, `[+1.60, +5.66]`), `A7 81.27%` (`+14.83 pp`), `A0/A1 0.00%`; `UnDeg = -0.02 pp`.
   - `residual_contention η=1` (`C1B`, `contention_valid=True`, `min_local=99.80%`): **`A4 = 94.38%`** vs `A3 90.04%` (`+4.35 pp`, `[+3.50, +5.19]`, `0.65 pp` shy of `+5 pp` near 4K ceiling), `A2 85.19%` (`+9.20 pp`, `[+4.08, +14.31]`), `A7 85.35%` (`+9.03 pp`), `A0/A1 0.00%`; `NuisTot = 0.070 vs 0.740/4.206/2.670` (`10.6×–60×` lower).
2. **4K 30-Shard Mechanistic Ablations (`B1..B4` + `ISO` + `CVA`)**:
   - `B1 (C1, lr=1.0)`: `+2.16 pp [+0.97, +3.36]`; `B2 (C1, lr=0.15)`: `+1.86 pp [-0.77, +4.48]`; **`B3 (C1B, lr=1.0)`: `+5.45 pp [+3.36, +7.54]`**; **`B4 (C1B, lr=0.15)`: `+5.88 pp [+2.26, +9.49]`** (point estimates strongly favor calibration dependence over `local_lr` protection, though 3-seed paired interaction CIs remain wide: `B4-B2 = +4.02 pp [-1.86, +9.90]`, `B4-B3 = +0.42 pp [-2.33, +3.18]`).
   - `ISO (A3 --isolate-local-qkv)` drops to **`83.19%`** (`NuisTot=1.751`); `CVA (A3 --centered-va-loss)` collapses to **`23.06%`** — ruling out both the local-QKV-only explanation and the uncentered-$L_{VA}$ confound.
3. **16K `B=4` Preflight + Full 3-Seed 16K Pilot (`24/24` shards, `2.64–2.83 GB` VRAM = `21.5–23.0%` of 12 GiB RTX 3080 Ti)**:
   - `standard_revision`: **`A4 = 94.87%`** vs `A3 92.40%` (`+2.47 pp`, `[+1.14, +3.80]`), `A2 88.48%` (**`+6.40 pp`, `[+2.75, +10.04]`**), `A7 84.34%` (`+10.53 pp`).
   - **`residual_contention η=1`** (`contention_valid=True`, `min_local=99.85%`): **`A4 = 91.98%`** (`3/3` strict `T/T` plateau; `100.00%` conditional copy; `local_kl_swap = 0.00295`, **`0.000%` local flips** — now `2.0×–7.7×` lower than all competitors!) vs **`A7 84.85%` (`+7.13 pp`, `[-0.12, +14.38]` df=2)**, **`A3 83.11%` (`+8.87 pp`, `[+0.0023, +17.74]` — `2.04×` mean growth vs 4K!)**, **`A2 78.01%` (`+13.96 pp`, `[-0.09, +28.02]` df=2)**; `NuisTot = 0.080` vs `0.965/7.733/1.708` (`12.1×–97×` lower); `lexical_distractor` **`+11.46 pp`** vs A3; `modality_only` **`+10.42 pp`** vs A3; `C=1` offset/lag sweep `96.88% vs 90.10%` (`+6.77 pp`, `eval_mode_s=False`).
4. **Full Caveats Disclosed**: Pilot decode latencies excluded due to GPU co-tenancy (`16K A4` `2.42–9.80 ms/tok` — exclusive 1 job/GPU mandated for confirmation); `5/90` ordinary plateau failures including `16K η1 A2/A3 s12` (`+2.15 pp` in `2500→2750`, `+0.29 pp` in `2750→3000`); compositional stress slices remain unsolved (`0–1.56%` across all arms).

### Requested Decisions
Please give a direct **GO / CONDITIONAL GO / STOP** verdict on launching **5-seed 4K + 16K Confirmation (`seeds 21–25`, homogeneous `4× RTX 3080 Ti`, exclusive 1 job/GPU, `B=4`, all 6 arms)** and address the 4 questions in Section 4 of `05_plan_fidelity_and_integrity_audit.md` (including ≥2 concrete next-step paths and exact gating criteria for unholding Gate 3 or Regime 2).

# Turn-6 Adversarial Ruling — ReMapKV 4K and 16K Pilot

**VERDICT: GO — authorize the full 120-shard, five-seed confirmation at 3,000 steps. Keep Gate 3 and Regime 2 on HOLD.**

The scientific evidence now justifies definitive confirmation. The largest remaining risk is that ReMapKV demonstrates a reproducible, practically meaningful improvement while narrowly failing its own preregistered architectural-advantage criterion.

Do not weaken that criterion.

## Independent verification

I inspected pushed HEAD [534f19c](https://github.com/erzhu419/MEIS/commit/534f19cdfea78f80d54723f393537bdb5232516c), both attachments, the implementation and all ten merged experimental ledgers at [055ad3c](https://github.com/erzhu419/MEIS/commit/055ad3cf3c543d80626abd1010dfaa94244d666e).

| Verification | Result |
| --- | --- |
| Attached documents match pushed Git blobs | PASS |
| Frozen benchmark SHA-256 | PASS |
| Merged ledgers inspected | 10/10 |
| Primary outcomes independently decoded | 184,320/184,320 |
| Training history entries counted | 270,000 |
| Recorded Triton fallbacks | 0/90 |
| Gate decisions independently recomputed | 10/10 consistent |
| Ordinary / strict plateau | 85/90 and 65/90 |
| Confirmation manifest dry-run | 120 unique jobs |
| P1-01 and P1-02 implementation corrections | Verified at source level |

My recomputed statistical intervals agree with the archived figures to numerical precision. I did not rerun CUDA training or independently obtain the original unmerged shards and raw logits.

The earlier forensic report's FAIL verdict applies to the pre-hardening revision. The current [Triton dispatch guard](https://github.com/erzhu419/MEIS/blob/534f19cdfea78f80d54723f393537bdb5232516c/remapkv/triton_scans.py#L38-L54) and [confirmation placement guard](https://github.com/erzhu419/MEIS/blob/534f19cdfea78f80d54723f393537bdb5232516c/remapkv/scripts/build_pilot_manifest.py#L113-L122) address the identified cases. Numerical equivalence remains tolerance-based.

---

# Q1. Gate 2 threshold, Path B and the significance of the 16K result

## 1.1 The strongest evidence so far

A4 now beats every eligible competitor on every seed across both primary regimes and both lengths.

That is **36/36 positive paired comparisons** across the four pilot ledgers.

These comparisons are dependent, so 36/36 is a descriptive consistency finding rather than a 36-sample significance test. Nevertheless, it substantially improves my assessment of architectural viability.

| Regime | Strongest competitor | A4 | Advantage | Quality criterion |
| --- | --- | --- | --- | --- |
| 4K standard | A3 | 96.09% | +2.02 pp | FAIL |
| 16K standard | A3 | 94.87% | +2.47 pp | FAIL |
| 4K contention | A3 | 94.38% | +4.35 pp | FAIL |
| 16K contention | A7 | 91.98% | +7.13 pp | Mean passes, CI fails |

The clearest prospective contribution is **robustness of dedicated query transport when integrating editable recurrent memory with a jointly calibrated contextual reader**.

This remains an empirically promising hypothesis.

## 1.2 Reject the 4K ceiling defense

At 4K contention, A3 achieves 90.04%. Its remaining headroom is approximately 9.96 pp. A4 needs approximately 95.04% to clear the quality criterion.

That is mathematically feasible.

The exact pilot counts are:

$$
Y_{A4}=5799,\qquad Y_{A3}=5532.
$$

The observed advantage is

$$
\frac{5799-5532}{6144}=4.3457\%.
$$

The required advantage is 308 net paired wins. You obtained 267, falling short by 41.

An equally informative secondary metric is relative paired-error reduction.

| Regime | A4 versus A3 relative error reduction |
| --- | --- |
| 4K standard | 34.1% |
| 16K standard | 32.5% |
| 4K contention | **43.6%** |
| 16K contention | **52.5%** |

These are meaningful improvements. Report them prominently as secondary evidence without converting them into an alternative Gate 2 criterion.

## 1.3 The length-dependent advantage is still statistically unresolved

I recomputed the paired length interaction directly from the seed-level outcomes.

$$
I_{\mathrm{length}}=
(Y_{A4}-Y_{A3})_{16K}
-
(Y_{A4}-Y_{A3})_{4K}.
$$

| Regime | Interaction | Paired 95% CI |
| --- | --- | --- |
| Standard | +0.46 pp | [−1.24, +2.16] |
| Contention | **+4.52 pp** | **[−4.64, +13.69]** |

The contention point estimate is encouraging. Its interval remains wide, and seed 13 has the disclosed cross-length reader and hardware drift.

Moreover, the A4–A7 contention advantage actually decreases by 1.90 pp between lengths.

Consequently, the 2.04× increase describes the observed A4–A3 mean gap. A general scaling advantage has yet to be established.

## 1.4 New mechanistic finding — The gain is overwhelmingly ordinary routing-error suppression

This is the most important additional finding from my ledger reconstruction.

At 16K contention, across 6,144 pairs:

| Metric | A3 | A4 |
| --- | --- | --- |
| Both pages retrieved correctly | 5,109 | **5,651** |
| Both payloads copied correctly | 5,106 | **5,651** |
| Revision-world page errors | 464 | **145** |
| Revision-world stale-page errors | 8 | **3** |
| Other revision-world page errors | 456 | **142** |

A4 prevents 319 revision-world page errors relative to A3. Only five of those net improvements concern stale-page selection.

The remaining **314 concern other incorrect pages**.

This matters for the paper's central thesis. Your evidence supports improved address discrimination, interference robustness and retrieval reliability. The incremental advantage attributable specifically to suppressing obsolete beliefs remains much less established.

I would add a diagnostic measuring the margin against both failure classes:

$$
m_{\mathrm{stale}}=s_{\mathrm{gold}}-s_{\mathrm{stale}},
$$

$$
m_{\mathrm{other}}
=s_{\mathrm{gold}}-
\max_{j\notin\{\mathrm{gold},\mathrm{stale}\}}s_j.
$$

Report both distributions and the corresponding error decomposition. No benchmark modification is required.

## 1.5 Hard ruling on the proposed conditional victory

Suppose confirmation produces:

- 4K contention advantage of +4.35 pp.
- 16K contention advantage of +8 pp.
- Positive confidence bounds everywhere.
- Perfect local preservation.
- Large nuisance-write reductions.

**That would be a credible conditional research result and a failed Gate 2 Quality Route.**

The [locked decision function](https://github.com/erzhu419/MEIS/blob/534f19cdfea78f80d54723f393537bdb5232516c/remapkv/phase2_experiment.py#L1048-L1138) requires both lengths to pass through the same route.

You could write a scientifically honest narrowed paper around that result. You could not declare formal Gate 2 success or unlock the subsequent architecture stages under the existing plan.

---

# Q2. Confirmation budget — 3,000 versus 4,500 steps

## Ruling — Lock 3,000 steps. Run 4,500 separately on pilot seed 12.

Changing the main confirmation budget now would introduce an unnecessary post-pilot intervention.

The convergence evidence is adequate for a fixed-budget comparison:

- All 24 A4 runs across the ten merged ledgers passed the ordinary plateau test.
- Both problematic 16K seed-12 competitor runs moved only +0.293 pp during their final interval.
- The remaining ordinary plateau failures are disclosed and localized.

The data justify confirmation at the validated budget. Claims of asymptotic superiority still require additional evidence.

### Separate convergence sensitivity

| Parameter | Setting |
| --- | --- |
| Length | 16K |
| Regime | C1B, η1 |
| Seed | **12** |
| Arms | A2, A3, A4, A7 |
| Steps | 4,500 fresh cosine |
| Batch | 4 |
| Reader | Identical verified seed-12 C1B initialization |
| Evaluation | Same pilot development and final panels |
| Confirmation eligibility | Excluded |

Seed 12 is particularly informative because it produces the largest A4–A3 and A4–A2 gaps and the smallest A4–A7 gap. It is deliberately selected as a diagnostic stress case.

Do not use seed 21 for this sensitivity analysis. Preserve all five confirmation seeds.

**Implementation trap:** the [manifest's default checkpoint list](https://github.com/erzhu419/MEIS/blob/534f19cdfea78f80d54723f393537bdb5232516c/remapkv/scripts/build_pilot_manifest.py#L24-L25) still ends at 3,000 even when --steps 4500 is supplied.

Explicitly specify:

Bash

`--dev-checkpoints 500,1000,1500,2000,2500,2750,3000,3500,4000,4250,4500`

If A3 recovers most of the gap, investigate training efficiency versus asymptotic quality using all three pilot seeds. Preserve the original confirmation protocol regardless of this diagnostic's outcome.

---

# Q3. Is A2 plus matched deadzone required before confirmation?

## Ruling — Post-confirmation ablation. Do not delay the main experiment.

A3 is already the most important architectural control because it shares the editable memory parameterization, deadzone, support statistics and initialization with A4.

Therefore, the A4–A3 advantage cannot be explained entirely by the presence of the deadzone.

However, the A3–A2 comparison changes multiple mechanisms simultaneously. I independently obtain

$$
\Delta_{\mathrm{A3-A2}}^{16K,\eta1}
=
+5.09\text{ pp},
\qquad
CI_{95\%}=[-0.34,+10.52].
$$

This is insufficient for a deadzone-specific causal claim.

### Exact A2-DZ ablation

Keep A2's recurrent state, decay, projections, training schedule and event-logit supervision fixed. Replace only

$$
\beta_t=\sigma(\ell_t)
$$

with

$$
\beta_t^{DZ}
=
\operatorname{clip}
\left(
\frac{\sigma(\ell_t)-0.4}{0.6},0,1
\right).
$$

Implement the transformation consistently in the eager and Triton paths and in nuisance accounting.

Preserve the raw-logit BCE objective.

A subtle but important distinction remains:

$$
S_t=a_t S_{t-1}
+\beta_t^{DZ}(v_t-a_tS_{t-1}k_t)k_t^\top.
$$

When $\beta_t^{DZ}=0$, the state still decays. Thus A2-DZ does not reproduce ReMapKV's exact no-write preservation.

A second optional control could set $a_t=1$ on zero-write events to isolate that difference.

### Correct the nuisance terminology

The current [nuisance measurement](https://github.com/erzhu419/MEIS/blob/534f19cdfea78f80d54723f393537bdb5232516c/remapkv/phase2_experiment.py#L1163-L1177) records accumulated gate mass.

Call it **nuisance write-gate mass**, since neither actual state displacement nor the number of destructive writes is measured directly.

For mechanism-specific claims, also quantify the realized state displacement on nuisance tokens or nuisance-only chunks.

---

# Additional mechanistic audit of B1–B4, ISO and CVA

## A. Calibration dependence is plausible, with insufficient evidence for exclusive attribution

The complete factorial permits a stronger analysis than individual cell comparisons.

Let $D_i$ denote the A4–A3 accuracy difference in cell $B_i$.

I recomputed the paired factorial contrasts.

| Effect on A4–A3 advantage | Mean | 95% CI |
| --- | --- | --- |
| Calibration, $(D_3+D_4-D_1-D_2)/2$ | **+3.65 pp** | [−0.72, +8.03] |
| Reduced local LR, $(D_2+D_4-D_1-D_3)/2$ | +0.06 pp | [−1.16, +1.27] |
| Calibration × LR interaction | +0.73 pp | [−3.00, +4.47] |

The point estimates strongly favor calibration dependence over LR protection.

The sample remains insufficient to establish calibration as the unique cause or to establish LR equivalence.

## B. ISO and CVA do not eliminate both alternative explanations

I explicitly withdraw the stronger interpretation proposed in the dossier.

**ISO:** Its failure establishes that cleaning the local QKV pathway alone is insufficient under the tested retraining procedure. The residual output, archive contextualization and shared FFN optimization remain coupled.

**CVA:** There is a more specific problem.

The [model implementation](https://github.com/erzhu419/MEIS/blob/534f19cdfea78f80d54723f393537bdb5232516c/remapkv/phase2_models.py#L846-L857) records the residual arm's already-shifted query context $x+\delta$. The [centered auxiliary implementation](https://github.com/erzhu419/MEIS/blob/534f19cdfea78f80d54723f393537bdb5232516c/remapkv/phase2_experiment.py#L139-L157) averages those contexts before applying a candidate correction.

It therefore evaluates approximately

$$
F_Q\!\left(\overline{x+\delta}+v\right)
-
F_Q\!\left(\overline{x+\delta}\right).
$$

The clean-context displacement originally motivating the diagnostic was

$$
F_Q(x+v)-F_Q(x).
$$

These differ for nonlinear $F_Q$.

The 23.06% CVA collapse demonstrates that this particular auxiliary formulation is damaging. It cannot eliminate the broader auxiliary-alignment confound.

**Do not change the confirmation implementation.** Retain these qualifications and, if necessary, evaluate clean-context centering afterward.

## C. Local preservation is genuinely encouraging, but statistical language matters

At 16K contention, A4 achieves zero local flips across 12,288 directional interventions.

The paired A4–A3 local-KL difference is

$$
-0.00296\text{ nats},
\qquad CI_{95\%}=[-0.00760,+0.00168].
$$

The descriptive advantage is real in these runs. A statistically reliable local-KL superiority claim awaits confirmation.

---

# Q4. Recommended paths and exact downstream authorization

## Path 1 — Immediate locked confirmation

**My recommendation.**

### Confirmation manifest

| Parameter | Locked setting |
| --- | --- |
| Seeds | 21, 22, 23, 24, 25 |
| Lengths | 4,096 and 16,384 |
| Regimes | Standard C1 and contention C1B η1 |
| Arms | A0, A1, A2, A3, A4, A7 |
| Training | 3,000 fresh cosine steps |
| Batch | 4 pairs |
| Primary evaluation | 2,048 fresh pairs per seed |
| Development | 1,024 pairs |
| Stress | 256 pairs per seed at both lengths |
| Hardware | Four RTX 3080 Ti |
| Placement | Per-seed, identical across lengths |
| Occupancy | One job per GPU |
| Precision | Existing IEEE-FP32 Triton |
| Total | **120 shards** |

I dry-ran the current generator and verified 120 distinct output, checkpoint and signature destinations. The proposed node ordering yields 72 jobs on jtl110gpu and 48 on jtl110gpu2.

Generate the manifests with explicit overrides.

Bash

`for L in 4096 16384; do
  python3 remapkv/scripts/build_pilot_manifest.py \
    --confirm \
    --seq-len "$L" \
    --seeds 21,22,23,24,25 \
    --arms A0,A1,A2,A3,A4,A7 \
    --regimes standard_revision,residual_contention \
    --nodes jtl110gpu2,jtl110gpu \
    --placement per-seed \
    --vram 10500 \
    --steps 3000 \
    --batch-size 4 \
    --eval-pairs 2048 \
    --dev-pairs 1024 \
    --stress-pairs 256 \
    --out "confirm_${L}.jsonl"
done`

The generator still defaults to B=1 for confirmation. The explicit batch override is essential.

Additionally:

- Record GPU UUID, host, actual concurrent GPU processes and timing-window occupancy.
- Preserve identical per-seed reader hashes across lengths within each regime.
- Merge with explicit expected arm and seed sets.
- Reject mixed numerical backends or unexplained fallbacks.
- Retain failed calibration seeds and their evidence without favorable seed replacement.
- Seal both regime hypotheses before inspecting confirmation outcomes.
- Keep all pilot timing excluded from efficiency evidence.

Per-seed host pinning and a 10,500 MiB reservation substantially improve scheduling discipline. Actual exclusivity still requires verification.

## Path 2 — Mechanism-first continuation if confirmation misses the gate

If the standard advantage remains approximately 2–3 pp and contention reproduces approximately 4–9 pp without clearing both lengths:

1. Record the formal Gate 2 failure.
2. Retain the complete confirmation cohort as negative evidence against the original threshold.
3. Run the 4,500-step sensitivity, A2-DZ and targeted clean-context auxiliary controls.
4. Add a revision-specific benchmark in which the stale page is deliberately a strong semantic competitor and unrelated distractor difficulty is independently controlled.
5. Register any subsequent architecture or benchmark claim as a new experiment with fresh seeds.

The key scientific question becomes whether dedicated query transport preferentially protects the correct revised address against competing evidence, beyond its general retrieval advantage.

This is a credible narrower research program even if the locked five-point engineering gate fails.

---

# Exact Gate 2 decision contract

For each regime $r$, length $L$, and eligible competitor $b\in\{A2,A3,A7\}$, define

$$
d_{s,L,b}
=
100\left(Y_{A4,s,L}-Y_{b,s,L}\right).
$$

At five seeds, the paired lower confidence bound is

$$
\mathrm{LCB}_{95}
=
\bar d-2.77645\frac{s_d}{\sqrt5}.
$$

### Quality Route

Require all of the following independently at both lengths:

- Mean paired accuracy advantage ≥5 pp against **each** eligible competitor.
- Paired 95% lower confidence bound strictly positive against each.
- Mean unaffected-query degradation ≤2 pp.
- Matched remote bytes and serial stages, with parameters and estimated decode FLOPs within ±8%.
- For contention, verified C1B, η1, at least 90% local accuracy in both worlds for every serial arm and seed, and mean revision-world local deficit ≤1 pp against each competitor.

With 10,240 primary pairs per arm and length, the accuracy threshold requires **at least 512 net paired wins against every eligible comparator**.

### Efficiency Route

Require against each eligible competitor at both lengths:

- Paired accuracy lower confidence bound strictly greater than −1 pp.
- Mean measured decode-latency reduction ≥15%.
- The same budget and applicable local-validity requirements.

Use independently verified exclusive-GPU timing.

### Decision matrix

| Confirmation outcome | Gate 2 | Gate 3 | Regime 2 |
| --- | --- | --- | --- |
| Standard passes same route at both lengths | PASS | Unhold | Unhold single-state |
| Only preregistered contention passes same route at both lengths | Conditional-scope PASS | Unhold within scope | Unhold single-state within scope |
| 4K quality fails, 16K quality passes, no efficiency route | **STOP** | HOLD | HOLD |
| Quality passes one length, efficiency passes the other | **STOP** | HOLD | HOLD |
| Contention validity or evidence integrity fails | HOLD pending valid evidence | HOLD | HOLD |

Keep separate verdicts for standard and contention. A contention-only success supports the explicitly registered conditional claim. Preserve the unconditional-standard outcome alongside it.

---

# Gate 3 and Regime 2 — Exact release conditions

If Stage 1 passes Gate 2, the [existing research plan](https://github.com/erzhu419/MEIS/blob/534f19cdfea78f80d54723f393537bdb5232516c/md/MEIS_v2_1_remapkv_plan.md#L200-L210) permits investigating the two-shell extension.

## Gate 3 — A6 must independently earn its complexity

Require resource-matched comparison against both A4 and matched-plasticity periodic CMS A5.

A6 must achieve either:

- **≥3 pp improvement** on the preregistered revision/interference/global-rule-plus-churn composite, or
- **≥30% relative reduction** in collateral retrieval errors at matched revision accuracy.

Retain the required no-salience ablation.

One important qualification remains. The near-zero global-rule results establish an unsolved capability. They provide no evidence that insufficient timescale separation is its cause.

I would first establish a learnable compositional positive control before investing in the two-shell model.

## Regime 2 — Pretrained single-state adapter

After formal Gate 2 success, authorize the single-state pretrained-adapter experiment with the planned controls, keeping NoLiMa and LongMemEval conclusions separate.

Include A6 only after Gate 3 success.

Do not transfer synthetic efficiency claims to pretrained inference without end-to-end latency, memory-traffic and Amdahl-ceiling measurements.

---

# Final Senior Area Chair assessment

The most credible contribution emerging from this project is:

> **Dedicated recurrent query transport improves retrieval reliability and limits collateral interference when integrating editable memory with an independently calibrated contextual reader.**

The strongest current evidence is the matched A3 comparison, especially the 542 additional paired page hits at 16K contention. The weakest part remains causal localization of that advantage to belief revision itself.

My assessment of the project's prospects has improved again. The architecture now has a reproducible positive pilot signal, a serious matched competitor, transparent negative results and an affordable confirmation protocol.

**Launch the 120-shard confirmation unchanged. Run the seed-12 convergence sensitivity separately. Defer A2-DZ until after confirmation. Preserve the original Gate 2 threshold even if the final result misses it by a fraction of a percentage point.**

ChatGPT 可能会出错。请核查重要信息。
