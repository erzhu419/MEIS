# MEIS Turn 7 · R3 closing batch

**Recommendation.** Add a separately versioned R3 mechanism study to Table 3 and its appendix. Start writing from `6f627e5` now. Keep the experimental branch separate. Report the outcome of the fixed contrasts regardless of sign. The restored portal is a candidate routing mechanism with a weighted peer score. Its strongest existing evidence concerns within-checkpoint behavior.

## Exact scope

This kit was generated from the experiment's `diag_4.jsonl` and `portal_verify_22.jsonl` at [f1322e7](https://github.com/erzhu419/MEIS/commit/f1322e7be95f810926ff05bd12a0d7ef4d3e9863). Their execution source is `730e5c2688eb26ea25334964cd09107e1ea16fec`. No tasks were submitted. Nothing in either Git branch was modified.

| Manifest | Jobs | Use |
|---|---:|---|
| `A_replay_5.jsonl` | 5 evaluations | Frozen step 1600 P checkpoints. Starts with s303. Both lengths. Preserve prefix 32, extend physical interventions to 128. |
| `B_controls_4.jsonl` | 4 fits | Original OFF and original sham for s304 and s305. Stock training commands with new destinations. |
| `C_init_5.jsonl` | 5 fits | Vanilla constructor and seed s301–305. Only copy address from context and set directory key to identity. Call this **V_AK**. |

A+B suffice to report a five-fit portal comparison with initialization explicitly bundled. Include C for the claim about the combined initialization. C cannot isolate the individual matrices. A separate vanilla arm copying only the address would allow an ordered decomposition of address first and key second.

## Launch contract

- Use the existing scheduler and pinned Ampere environment. The three JSONL files are separate queues. No changes to the frozen executor or modules are required. Each result directory is under `hegelkv/runs/quotient_T7/` in the existing experimental worktree.
- The templates inherit absolute paths and `skip_launch_staging=true`. Make `T7_entry.py` available as `/home/erzhu419/mine_code/MEIS_T7_closure/T7_entry.py` on both workers outside the repo, or regenerate the manifests with the matching wrapper path. Keep each pilot `ckpt_latest.pt` readable on its assigned node. If workers have separate disks, pin each replay to its checkpoint's node or stage an identical copy and verify its digest. The other jobs have no checkpoint dependency.
- Preserve the original model checkout, environment, FP16, phase sequence, batches of four pairs, held-out seeds, and evaluation ordering. Record the actual checkout, wrapper digest, job manifest digest and checkpoint digests with the results. The Git SHA by itself cannot identify the wrapper. Use the same run identity and data for frozen vanilla before attributing the V_AK difference.
- First dispatch s303 replay and one V_AK job alongside missing control fits. Verify the s303 16K prefix has 52 hop queries, 22 prediction changes, four D/F changes, no no-hop changes and +18 net correct answers with the edge present. Verify 3,072 records per length. If these disagree, investigate provenance or backend before expanding the replay. A mismatch is a diagnostic finding. Keep all valid fits.
- A and C execute an external wrapper. B uses the original runner directly. A checks the resume step and fixed phase count so its training loop is empty, and wraps the native readback to log existing outputs. C records pre/post tensor digests and asserts that exactly two weights changed with identical RNG state. C labels final JSONs `m4_vanilla_aligned_AK`. The additional `audit.json` is required for A and C. A also emits `queries.jsonl`. Start with fresh paths. Do not mix interrupted runs into final results.
- The current wrapper assumes the source's single-process execution and one R3 regime. It has passed local source parsing, manifest validation, synthetic callback tests and count reconstruction. PyTorch/CUDA and the original remote checkpoints were unavailable here. It has not been exercised against the actual model. The replay memory request of 4,800 MiB is an estimate. The optimizer and AMP settings come from the seed-matched pilot.

To regenerate in a new local directory, use the following command after unpacking.

```bash
python build_jobs.py /path/to/MEIS_quotient/workflow/02_quotient_wormhole \
  --wrapper /home/erzhu419/mine_code/MEIS_T7_closure/T7_entry.py \
  --output ./fresh_manifests
```

To reproduce the integer reconstruction from the original, unchanged table, run the next command.

```bash
python audit_scoreboard.py /path/to/03_pilot_scoreboard.md
```

## Analysis lock

Use 16K 128-pair OOD accuracy, seed-paired P minus OFF, as the principal contrast for the extension. Show 4K and 16K Branch E as secondary. This is a post-pilot study. Render all five seed deltas and sample SD. The evaluation scene bank changes with the training seed. Preserve the two worlds, 24 probes per pair, and interventions together. If estimating uncertainty from rows, resample paired fits and then whole scenes within fit. With five fits, report the raw range and leave-one-fit-out sensitivity as well. A two-sided sign test at five positive independent signs yields .0625 for a single contrast. The two lengths and the two disable tests share models.

Use the existing standard result JSONs for all training-arm accuracy contrasts. In A, `normal` is the normal forward prediction, `before` the diagnostic replay baseline, `after` the first selected directed edge disabled, `all_off` all physical edges disabled with vertical peer scoring still available, and `q_off` both enhancements disabled. Check `baseline_mismatch` and no-hop flips before combining contrasts. If normal and diagnostic predictions differ, retain their respective paired baselines. Log the prefix and remaining 96 scenes independently and report the full 128. Check the native summary against the row aggregates.

1. **Retrained policy value** = P − OFF.
2. **Total same-fit dependence** = normal − q_off.
3. **Backbone difference** = q_off − OFF. Its sum with (2) equals (1) on matched observations.
4. **Physical traversal conditional on peer scoring** = before − all_off. First-edge sensitivity = before − after. They can differ through rerouting. Neither is additive with (2).
5. **Initialization** = V_AK − vanilla. Residual implementation and RNG-order difference = OFF − V_AK. The shared-basis interpretation is supported if the first contrast carries the gain and the residual is small. Use the numbers regardless of sign.
6. **Specificity** = P − sham, reported together with sham − OFF. Existing sham recomputes similarities after rotating endpoints. It is an intentionally mismatched negative control.

For the four s303 control flips, filter length 16384, scene below 32, branch D or F, and `before != after` in the replay's `queries.jsonl`. Inspect scene, world, probe, crossed state, first edge, paid pages before/after and truth. D tests an unrelated page. F tests fallback in the presence of contradictory evidence. Count original-only correct, disabled-only correct and wrong-to-wrong separately. Four changes can represent repeated probes of one scene. The control-flip statistic here measures physical deletion. Report logical-interchange controls on their own.

## Interpretation rules

- A positive full-cohort first-edge result and an all-edge effect support useful physical routing under the trained policy. A weak P − OFF comparison limits claims of incremental architectural benefit. A prefix-only effect belongs in the appendix.
- A literal zero-distance claim requires stronger work. Use a hard class-level beam with unique candidate classes, representative provenance and one bounded child expansion per class. A weight-preserving graph randomization should conjugate the class graph by a within-level, within-size permutation, moving weights with it. Report unchanged tiny strata, post-dedup offer counts and realized hops. Treat these as new studies.
- A donor search that composes affine transformations needs a role frame, signed scale, offset and current residual. Check permutation composition, held-out calibration, rejected links and revoked links. The downstream reader can defer role conversion only when earlier selection is equivariant or all necessary evidence is already present.
- R4 and R6 measure zero observed physical hops alongside nonzero score overrides. The R6 pilot metric is paired routing. No additional claim on generated answers follows from these runs.
- Keep R6 OFF, the M2 normalization experiment and a glued repair out of this batch.

## Files and provenance

The counts in `counts.json` are reconstructed from rounded seed-level percentages, using the compact sampler's fixed number of probes. They are not raw logs. For the implementation see [benchmark](https://github.com/erzhu419/MEIS/blob/f1322e7be95f810926ff05bd12a0d7ef4d3e9863/hegelkv/bench_suite.py#L592-L625), [executor](https://github.com/erzhu419/MEIS/blob/f1322e7be95f810926ff05bd12a0d7ef4d3e9863/hegelkv/executor.py#L2053-L2084), [evaluation](https://github.com/erzhu419/MEIS/blob/f1322e7be95f810926ff05bd12a0d7ef4d3e9863/hegelkv/train_eval.py#L882-L944) and [portal geometry](https://github.com/erzhu419/MEIS/blob/f1322e7be95f810926ff05bd12a0d7ef4d3e9863/hegelkv/quotient/m4_quotient.py#L44-L92).

