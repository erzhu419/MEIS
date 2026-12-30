# What Must a KV Router Remember? Separating Update State, Search Width, and Answer Quality

**MEIS v3 · Turn 6 · Decision for the writing team**

**APPROVE_CODE_STAGE_COMPLETE** at [bc453b7](https://github.com/erzhu419/MEIS/commit/bc453b7f7950f0d386300058fda950951ce19750). Move to `paper-writing-relay`. Freeze the training runs, configurations, thresholds, benchmark slices and primary outcomes. Preserve both the Turn 5 miss and the Route B transfer result. No further model calls, code changes or threshold searches are needed for this paper.

## Abstract draft

A system that answers questions about changing facts must preserve an update, locate the evidence it selects, and read that evidence correctly. We separate these operations using controlled pairs of histories with different correct answers. Removing the distinguishing notice from the reader makes paired success impossible for a deterministic system with no surviving update state. A redacted address dictionary suffices to preserve the distinction. With the notice retained, a supervised writer and a symmetric tree locate both target pages in 97.92% of 64 pairs at 16K, averaged over three fits, with peak routing width 16 versus 246 for flat search. Reusing the resulting page decisions with a frozen Qwen2.5-3B-Instruct reader yields 40.10% paired code accuracy, compared with 40.63% given the target page and 20.31% with the full cache. With the notice removed from the reader, the corresponding routed and target-page results are 36.98% and 37.50%. On evidence-preserving LongMemEval knowledge-update histories, a lexical policy changes no binary outcomes against SnapKV, while a synthetic-trained policy intervenes on at most two of 78 questions at 16K. The controlled task demonstrates reusable addressing across readers. Deciding when to revise open-domain evidence remains unresolved.

## Central argument

**Tier S — Identifiability and sufficiency.** R6 is a controlled synthetic binding task with genuine generation by frozen readers. Give two worlds distinct targets and a shared question. In Evicted, neutralize the directive page and exclude it before reader prefill. A deterministic reader with identical surviving input and no additional world-specific state returns the same first code twice. Its paired success must be zero. A distinguishing state is necessary in this two-world design. The redacted entity-to-vault dictionary plus address directory demonstrates sufficiency for routing under this grammar. A learned writer is one implementation. Introduce this control in the first results section.

**Tier S — Reusable page decisions.** The supervised writer saw the notice with payloads redacted. A frozen 1.5B pipeline selected one remote page, and the 3B reader consumed the page address under the same page layout, sink and local tail. The 3B reader needed no router retraining. The transported object was a page ID. The routing components receive task supervision, and the Qwen backbone weights remain frozen. Retained is the primary empirical comparison with Full KV because both paths have access to the directive. The difference is a system comparison including supervision, memory, routing and readout. Attribute the width result to the 1.5B selector.

**Tier A — Architecture depends on the operation.** The simplest symmetric tree anchors R6. Use R3, R4, R5 and selective stopping to identify where alternate designs change allocation or behavior. The five-seed R3 means supersede the three-seed ordering. Logical edge sensitivity and the effect of removing a physical hop answer different questions. Joint routing width measures simultaneous choices. Report total work, peak nonrouting width, state and timing separately.

**Boundary — A good address and a useful intervention are different targets.** At 1.5B, the lexical policy fires often without fixing a binary error. The learned gate rarely acts. At 3B the annotated role-and-replay diagnostic has the highest observed KU 16K scores, with a two-hit net lead over SnapKV. The test cannot separate role choice, evidence access and final-token replay.

## One quantitative connection between the experiments

For deterministic evaluation on the same question and reader, let \(Y_i\) be binary success and let \(D_i\) indicate that the two policies can present different reader inputs or computation. If \(D_i=0\) implies exactly the same output, then

\[
\left|\bar Y_A-\bar Y_B\right|\leq \frac{1}{n}\sum_i D_i,\qquad
\bar Y_A-\bar Y_B\leq\frac{1}{n}\sum_i D_i(1-Y_{B,i}).
\]

This follows by cancelling the identical rows. The second bound counts opportunities to repair a baseline error. Apply within fit and then average, keeping the evaluation unit fixed. These are accounting bounds on observed cases, with no distributional assumptions or confidence interpretation.

- **R6.** Use a pair as the unit and set \(D_i=1\) when either forced page differs from Oracle-Page. With identical readout on page matches, only 1, 3 and 0 pairs per fit can differ. The maximum absolute gap of the three-fit average is \(4/(3\cdot64)=2.08\) pp. The observed gap is 0.52 pp for each condition. Verify forced-page identity on matched rows before stating this as an empirical bound. The small gap follows from high routing accuracy plus a shared reader path.
- **KU.** Use a question as the unit and set \(D_i\) to the frozen activation flag, with the inactive slate and token equality assertion. At 16K the three WY fits activate on 1, 0 and 2 questions. Even if every activation fixed a miss, the mean gain could be at most \(3/(3\cdot78)=1.28\) pp. No single fit could add four hits, the earlier Turn 5 target for RD. This is a descriptive reference for Route B. The regression on a previously correct item makes the true opportunity set smaller. A new threshold would define a different policy.
- **Replay exception.** A final-token replay changes the computation even when the chosen pages stay fixed. Counting only page changes would produce a false bound here. NoLiMa supplies the observed counterexample.

## Main text · exactly four tables

### Table 1 · How much of the oracle result survives a reader change?

Order Retained before Evicted. Use one block per reader and condition. Each triple is a vector of successful pair counts over the same 64 pairs. The other percentages are means over the three fits where applicable. Display exact oracle fractions to avoid a 40.62 versus 40.63 rounding dispute. Use a single rounding convention throughout.

| Reader and cohort | Arm | Pairs routed | Pairs correct | Paired % | World % | Stale % |
|---|---|---|---|---:|---:|---:|
| 3B retained 16K | Full KV | — | 13 | 20.31 | 42.97 | 8.59 |
| | Oracle-Page | 64 | 26 | 40.63 | 60.94 | 0 |
| | 1.5B B1 pages | 63 / 61 / 64 | 26 / 25 / 26 | **40.10** | 60.16 | 0.52 |
| 3B evicted 16K | Full surviving KV | — | 0 | 0 | 26.56 | 26.56 |
| | Oracle-Page | 64 | 24 | 37.50 | 60.16 | 0 |
| | 1.5B B1 pages | 63 / 61 / 64 | 24 / 23 / 24 | **36.98** | 59.64 | 0.26 |
| 1.5B retained 16K, Lane 8 | Oracle-Page | 64 | 21 | 32.81 | 57.03 | 0 |
| | B1 | 63 / 61 / 64 | 21 / 21 / 21 | **32.81** | 57.03 | 0.26 |
| 1.5B evicted 4K, Lane 8 | Oracle-Page | 64 | 56 | 87.50 | 92.19 | 0 |
| | B1 | 64 / 64 / 64 | 56 / 56 / 56 | **87.50** | 92.71 | 0 |

**Caption.** Raw completion, at most 12 generated tokens. Score the first isolated four-digit sequence against the target. Both worlds must be correct. World and stale rates use 128 worlds per fit. Three fits repeat 64 pairs. On 3B, s1 and s3 tie oracle paired counts in both conditions. Only s3 matches all displayed oracle metrics in both. Mean retained gain over Full KV is 19.79 pp. Relative to the 1.5B Lane 8 retained mean, the 3B gain is 7.29 pp. The 7.81 pp difference belongs to the oracle counts or tied fits. These are observed differences.

**Readout check.** On Ampere, Lane 8 found zero first-step logit, token or code discrepancies on the 380/384 retained 16K and 384/384 evicted 4K fit-worlds with matched pages. Keep the two lengths explicit. Use 32.81% for single-backend retained parity. Preserve the older heterogeneous 36.46% result in the provenance appendix. The 3B archive supports token and code comparisons only.

### Table 2 · What information survives, and how wide is the search?

**Panel A, state intervention.** Rows are operative, neutral and swapped notices. Columns are update visibility, paired address correctness against the original target, and whether the selected address follows the substituted notice. Show Lane 9 Evicted 16K first, where the intervention reaches only the writer. Operative routing succeeds on 64/64 pairs, neutral and swapped on 0/64 against original targets, and the swapped route follows the substituted notice in every case. Report 383.43 mean serialized bytes for the operative map at 16K, plus the directory requirement. That number excludes total process memory and reader KV. Keep Lane 9 generation on its own SM75 backend in the appendix. In Retained a swap can affect both writer and reader.

**Panel B, archived 1.5B comparison.** Show retained 4K paired generation alongside the 16K search widths and 16K paired routing. Source all columns from the same external suite. Label lengths in every heading.

| Arm | Retained 4K paired % | Retained 16K paired route % | Retained 16K route width |
|---|---:|---:|---:|
| Writer + B1 | 89.06 | 97.92 | 16 |
| Writer + M4 vanilla | 88.54 | 96.88 | 20 |
| Writer + M4 bridge | 85.94 | 90.62 | 28 |
| Writer + flat | 86.98 | 94.27 | 246 |
| Oracle-Page | 89.06 | supplied | — |
| Full KV | 14.06 | — | 247 |
| Quest-Decode, K=8 | 6.25 | — | 247 |
| SnapKV, K=8 | 4.69 | — | 247 |
| Quest-HierTree, K=8 | 3.12 | — | 146 |

**Caption.** Local page-level implementations. Learned pipelines receive task supervision and write-time processing. The external methods receive no such training. Evicted readers without update state score zero by construction. The 15.4-fold comparison concerns B1 versus the same writer with flat search, \(246/16\). Report selector width separately from actual reader work. The 3B pipeline runs the 1.5B selection stage or reuses its saved addresses.

### Table 3 · Where does architecture change behavior?

Use compact panels with different native metrics. All entries below refer to 16K. Retain fit counts and dispersion in the typeset table.

| Panel | Main comparison | Mandatory counterevidence |
|---|---|---|
| A · R3 compact OOD, five fits | Poincaré M4 vanilla 87.88 ± 1.90% at width 20, B1 72.36%, flat 93.96% at 1019 | M4 bridge 76.91%, M6 63.98 ± 24.04%. M2 70.39% vs edges-off 73.79%. M2 logical redirect .9431, first-edge removal effect −1.80 pp measured as before minus after. |
| B · R4 native, five fits | Euclidean M4 19.90 ± 5.99% at width 28 vs curved bridge 10.96%, M4 vanilla 15.18%, flat 14.01% at 768 | Euclidean mean hops 0.00. R3 vanilla and R4 Euclidean differ in several design choices. Claim a change in ordering across tasks. |
| C · R5 packed, three fits | Shared public sketch, M5 HV .2565 vs .0430 flat and .0417 B1. Width 22 vs 1023. Two settings recover the reported seven-setting HV and floor at both lengths. | Private accuracy 57.14% vs 100% flat. Without the sketch, 16K HV reverses to .0061 vs .0302 flat. The 5.97× ratio is for HV alone. |
| D · Early stopping, three fits | M2 calm public stop 90.9%, dense public stop 18.0%, selectivity .729. Calm depth 7.21 → 5.06 vs M2 no-stop. | Zero private stops observed. Only fully contained public spans receive positive STOP supervision. Overall accuracy 61.39 → 61.18%, tokens 144 → 139.6. Calm accuracy 51.30% vs B1 87.43%. |

The strongest mechanism statement is that a router can learn selective stopping on eligible public inputs. Positive stop cost also extends the address-sketch bonus to STOP candidates. Interpret zero private stops as an observed outcome under that supervision. Large logical redirect rates alone cannot establish that executing a shortcut benefits the answer. Include one sentence on weak native R1 and clustered R2 development outcomes.

### Table 4 · Can the policy decide when to intervene in public histories?

**Panel A, evidence-preserving KU.** Report local number-normalized substring hits and token F1. Use 75 questions at 8K and 78 at 16K. Separate deployable policies from evaluator interventions with a rule. The 1.5B S, Q, RD, R0 and Oold rows use the sealed Turn 5 matrix. The 1.5B Orole row uses the Route B evaluation with its matched S. The 3B block uses Route B.

| Reader | Method | 8K hits / F1 | 16K hits / F1 |
|---|---|---:|---:|
| 1.5B | S, SnapKV | 43 / .2105 | 50 / .2481 |
| | Q, Quest-HierTree | 45 / .2218 | 40 / .2057 |
| | R0, replay control | 43 / .2095 | 50 / .2684 |
| | RD, lexical policy with replay | 43 / .2095 | 50 / .2630 |
| | Oold, annotated exclusions | 48 / .2231 | 51 / .2449 |
| | Orole, annotated sessions + replay | 45 / .2236 | 50 / .3212 |
| 3B | Full KV | 39 / .3073 | 41 / .3882 |
| | S | 40 / .3011 | 40 / .3783 |
| | Q | 31 / .2664 | 30 / .2970 |
| | Oold | 40 / .3072 | 40 / .3959 |
| | Orole | 38 / .3135 | 42 / .4095 |

**Required text.** The prespecified 1.5B RD–S 16K comparison had zero fixes and zero losses, with ΔF1 +.0149 and paired bootstrap interval [−.0136, .0519]. The alternative quality gate also failed. Replay alone attained higher F1 than RD. At 3B, Orole led the observed 16K metrics but gained only two hits over S (nominal paired \(p=.7266\)) and one over Full KV (\(p=1\)). Its benefit cannot be assigned to role classification alone. Oold has zero net advantage over S on 3B at both lengths. A net zero can include offsetting flips.

Q denotes the local Quest-HierTree configuration with K=16, two dense early layers and beam 32. It trails S by ten 16K hits on each reader (nominal \(p=.01294\) each), using overlapping questions. At 8K the direction changes from +2 on 1.5B to −9 on 3B. Keep these as secondary observations. Previously inspected KU data make even the locked comparison exploratory for generalization.

**Panel B, intervention frequency and transfer.**

| Comparison | Result | Interpretation |
|---|---|---|
| Synthetic validation, three fits each | WY / pairwise / current-only mean stale F1 .663 / .630 / .658 and global FPR .011 / .014 / .010 | WY has the largest mean validation F1. Current-only has the lowest mean global FPR. The composite includes effective role accuracy. |
| KU 16K, lexical RD | 45/78 activated, zero binary flips vs S | Frequent interventions without an observed binary benefit. |
| KU 16K, WY B_Snap | 1 / 0 / 2 activations, net 0 / 0 / −1 hits | All three validation-locked fits have limited opportunity to improve. |
| NoLiMa 4K and 16K | Each of five fixed checkpoints inactive on 100/100 at each length. S remains 5/100 and 1/100. | Observed identity under abstention on the same cases. Orole gains four 16K hits with unchanged pages through replay. |

Training uses synthetic episodes. Validation selects both thresholds and checkpoints. The reported nine validation results are selection outcomes. Do not promote them to held-out synthetic test results. Public evaluation used all three WY fits and one selected fit per ablation. The pure-synthetic training claim is compatible with prior inspection of the public task and with annotation-dependent pack construction.

## Main text · exactly two figures

**Figure 1 — Where an update survives.** Panel A draws two worlds sharing a question and conflicting target codes. Branch the public notice to the redacted writer and, in Retained only, to the reader. Show removal before Evicted reader prefill. Include the dictionary control next to the learned writer. Draw one page address feeding each compatible frozen reader, with independent KV computation. Panel B plots 16K paired routing, paired generation and Oracle-Page generation in separate columns. Use dots for all fits, a marker for the mean and hollow symbols for the oracle. Show 1.5B retained, 3B retained and 3B evicted. Mark the no-state Evicted zero as structural. Leave 1.5B evicted 4K in Table 1.

**Figure 2 — When can an intervention change the answer?** Panel A compares the four route disagreements over three R6 fits with the single net paired deficit in each condition. Label the denominator “64 pairs repeated across three fits.” Panel B shows separate KU 16K bars for policy activations, fixes and losses against S. Plot RD and each WY fit separately. Use the actual active counts, with no pooled pseudo-sample. Panel C pairs 16K SubNum hits and F1 in separate small plots for S, Q, Oold and Orole, faceted by reader. Include the output caps and a NoLiMa inset showing four gains despite unchanged slates. Do not join cross-reader points into a scaling curve.

## Appendix placement

| Location | Material |
|---|---|
| A · Task and visibility | R6 pair grammar, payload redaction, state visibility, directory, preserved state requirement, scoring regex and raw prompts. Include eviction order, same-input checks, local and sink policy, and the distinction between selection and reader computation. |
| B · Reproduction and paired readback | Run SHAs, checkpoint hashes, seeds, training and warmup, model revisions, kernels and precision. Lane 8 conditional parity, Lane 9 intervention grid, 3B pair flips, timing and VRAM. Keep original mixed-backend rows separate from the matched subset. |
| C · External controls | Full 1.5B retained and evicted K grid, Quest variants, SnapKV, Mean-Key, StreamingLLM, Full KV, unrelated questions, stale copies, mean scores and costs. Explicitly name any unavailable cells. The 3B R6 comparison contains Full KV and Oracle-Page only alongside B1. |
| D · Mechanisms | Full R1–R5 banks by length and seed, R2 development status, physical disable and training ablations, negative M6 findings, two-setting utility residuals, indexed and unindexed allocation, stop eligibility, tokens, node visits, widths and accuracy by slice. |
| E · Public evaluation | KU evidence-preserving packer, skipped IDs, prompt and local metrics. Shared 75-question analysis, role source and ambiguous cases, read timing, budgets, attention metrics, all replay/random controls, per-question discordances and exploratory intervals. Earlier destructive prefill interventions get a separate panel. |
| F · Synthetic transfer | Domain/template inventories, train 4,096, validation 512 and reserved test 512, nine validation checkpoints, selection formula, five frozen transfer checkpoints and all thresholds. B_Snap_R adds a boost term. B_Tree performs exhaustive leaf ranking after hierarchical scoring. Include NoLiMa construction, abstention, examples and any query substitutions. |

## Publication checklist using the saved outputs

### One high-value readback before claiming item-level agreement

Join the 3B R6 `items.jsonl` rows by condition, length, pair ID and world, then pivot on arm and router fit. Expect 64 pairs × two worlds × five arms per condition. Check unique rows, test split, run identities, matching input hashes across arms, neutralized world equality in Evicted, and eligible page IDs. Verify that exported forced pages equal the selector output. Compare token IDs and the first code against the oracle on equal-page worlds. Compare generated IDs within a reader only. Preserve the 1.5B source-route identity and question/prefix digest checks separately.

- For each fit, report gains and losses in **paired correctness** against both Oracle-Page and Full KV. Identical aggregate counts can conceal opposing flips. Given output identity on page matches, s1 and s3 should have zero paired flips against Oracle-Page. For s2 the only possible gain/loss counts are 0/1 or 1/2. Report the observed case.
- For uncertainty, resample 64 pair IDs 10,000 times, keeping both worlds and all fits together. For each resample average the within-pair differences across fits and pairs. Report a percentile interval conditional on these trained fits and the three fit counts separately. No independent \(n=192\) inference, seed-level equivalence test or claim of identical 3B logits.
- If the rows are unavailable, retain the observed means and count ties. Omit itemwise agreement, the empirical mismatch bound and any paired interval that requires the missing rows. The code freeze stands.

### Disclosures that affect interpretation

1. **Reader budgets.** The 1.5B KU matrix and Route B evaluation use a 32-token cap. The 3B KU launch defaults to 64. Neither archived Route B launch overrides the cap. Check saved summaries. At 16K S moves from .2481 to .3783 F1 (+.1302) and 50 to 40 hits. Orole moves from .3212 to .4095 (+.0883) and 50 to 42 hits. Comparing 1.5B S against 3B Full or Orole changes the method. Use descriptive comparisons. To support an additional matched-cap statement, decode the first 32 saved generated token IDs per 3B answer using its tokenizer and EOS rules, rerun the frozen scorer on matching IDs, and report truncation frequency. Preserve original scores. Avoid claims about concision or the causal effect of model size.
2. **Information access.** KU uses annotated evidence to construct packs before distractor filling, and the instruction requests the most up-to-date answer even for historical questions. Separate learned routing inputs from evaluator-only annotations. Orole combines evidence-session access, a question parser and sparse final-prompt-token replay. At 16K, 39/78 roles were ambiguous. The source role labels are provisional. Oold operates at selection time on annotated earlier evidence. Treat both as diagnostic interventions. Neither is a global upper bound.
3. **Statistical units.** Use within-question paired contrasts, exact two-sided McNemar tests on discordant binary outcomes, and question bootstraps for F1. Keep the failed primary visible. Report the remaining tests as nominal exploratory comparisons with their multiplicity and repeated cohorts. The two Q–S results share questions. Never multiply the sample size by the number of readers, arms or checkpoints.
4. **What the learned score measures.** Synthetic AUROC near .99 concerns stale units. KU-versus-NoLiMa AUROCs .2376 and .3965 concern document cohort labels using guarded maxima for WY s1 and s3. They cannot estimate stale-label calibration. The role guard already attenuates predicted comparison items. Seven of seven high-score cases per cited fit have matching S and Oold binary outcomes. This gives no evidence for lowering the threshold and leaves other policies unidentified. Do not pool those subsets as 14 distinct questions.
5. **What the engineering audit establishes.** Report the project’s 36/36 CUDA tests and `PASS_P0_ZERO` as engineering checks. Distinguish the manuscript snapshot `bc453b7`, Route B execution `ff55098`, and the Turn 5 aggregate's recorded execution `0a6025a`. Keep original device and kernel information. Cite the scoreboards as sources of the empirical cells.

## Pinned evidence for the writing team

- [Turn 6 dossier](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/workflow/01_v3_hegel_kv/32_routeB_milestone_dossier.md) and [Turn 5 scoreboard](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/workflow/01_v3_hegel_kv/30_t5_open_domain_and_parity_scoreboard.md) with [machine-readable summary](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/workflow/01_v3_hegel_kv/30_t5_open_domain_summary.json).
- [Five-seed architectural results](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/workflow/01_v3_hegel_kv/22_master_final_scoreboard.md), [selective stopping](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/workflow/01_v3_hegel_kv/24_r6v4_and_earlystop_scoreboard.md), [external suite](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/workflow/01_v3_hegel_kv/26_external_sota_quest_public_bench.md).
- [Input construction](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/hegelkv/sota_bench/datasets.py#L153-L263), [state control](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/hegelkv/sota_bench/run_t5_matrix.py#L166-L230), [3B replay](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/hegelkv/sota_bench/diag_qwen3b_ceiling.py#L505-L575), [KU intervention](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/hegelkv/sota_bench/diag_qwen3b_ceiling.py#L132-L226), [learned policy](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/hegelkv/sota_bench/kvbind_nl.py#L398-L434) and [selection and public evaluation](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/hegelkv/sota_bench/train_eval_kvbind_nl.py#L253-L515).
- [1.5B launch](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/workflow/01_v3_hegel_kv/routeB_stage3B_zeroshot_5.jsonl) and [3B launch](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/workflow/01_v3_hegel_kv/routeB_stage3A_3b_ku_ampere.jsonl). The applicable token limits are set in [the 1.5B evaluator](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/hegelkv/sota_bench/train_eval_kvbind_nl.py#L496) and [the 3B evaluator](https://github.com/erzhu419/MEIS/blob/bc453b7f7950f0d386300058fda950951ce19750/hegelkv/sota_bench/diag_qwen3b_ceiling.py#L714-L715).

**Review scope.** The dossier matched the pinned file. This handoff uses the pinned source, launch manifests, Turn 5 aggregate and reported Route B results. The raw Route B item streams were unavailable for independent reanalysis. No model runs or repository changes were made.

