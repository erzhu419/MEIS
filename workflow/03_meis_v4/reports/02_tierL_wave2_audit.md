VERDICT: FAIL_P0_OPEN

# Tier-L Pass 1 · MEIS v4 Wave 2

Audited "'`meis-v4-deep-exploration` at `2a809ba` on CPU. **Two scientific P0s.** The requested protected-path diff against `744ff24` was empty. Additional checks used real benchmark inputs in memory. Only this report was written.

## P0 · Track 4 counts paths as competing members

Visibility, cycle, hop, error and affordability masks precede FP32 `amax`. STOP is excluded. R3 deduplicates targets first. R4 sets `top_pages=1` and skips that pass. Counting slots and comparing with the first offer for the lowest ID lets a better path to the same node register as a peer win. See `hegelkv/v4/run_track4.py:132`, `hegelkv/executor.py:1297-1340,1439-1466`, `hegelkv/v4/track4_quotient_fiber.py:84-93,148-179,255-283` and `workflow/03_meis_v4/reports/track4_build_report.md:38-44`.

Recounted `argmax_switch_rate` on feasible offers from `run_track4.py --arm t4_contract_fiber_portal --regime r4 --device cpu` with the indicated `--seed` and `--eval-lens`, otherwise defaults.

| Seed / length | Reported | Best path per distinct physical ID | Evidence |
|---|---:|---:|---|
| 5 / 4096 | 52/97 | 52/89 | Eight extra contests, including CHILD and EDGE to 212 |
| 4 / 16384 | 14/52 | 12/50 | EDGE −4.972 and CHILD −4.538 to 981 alone counted as a switch |

**Fix** — After `fits`, retain the highest feasible non-STOP score per request and target, breaking ties by original path order. Use that mask for class reduction and the reference top-B counters. Keep original slot indices, supervision and pre-pruning width. Test both rows above. The physical winner was correct in each case.

## P0 · Track 6 persistence never activated in the reported native R2 run

Replayed the seed-1, 100-update run in `workflow/03_meis_v4/reports/track6_build_report.md:44-61`. Counted `_page` returns with `persistence > 0` at valid event positions.

| Full arm | Positive persistence / events | OBSERVE entering pending | Majority OBSERVE commits |
|---|---:|---:|---:|
| Training | 0/361,552 | 2/2,400 | — |
| 4096 test | 0/14,464 | 0/96 | 53/96 |
| 16384 test | 0/39,040 | 0/96 | 44/96 |

The norm-driven direct probability exceeded 0.964 on every test OBSERVE. Writes clear pending. Closed gates queue only candidates with raw eligibility above 0.5. Native event loss trains this score against commits, labeling both prefix observations negative where synthetic training labels them eligible. Persistence requires two matching pending entries. See `hegelkv/v4/track6_m3_revival.py:53-58,82-94,136-170`, `hegelkv/v4/run_track6.py:70-92`, `hegelkv/train_eval.py:224-237` and `hegelkv/bench_suite.py:373-379`.

Forcing only the persistence multiplier to zero left every evaluation logit unchanged. Full scored 20/320 (6.25%) and 22/320 (6.875%) against legacy'"'s 25/320 (7.8125%) at each length. At both lengths full lost four DETAIL hits (12 vs 16) and one final flip. Two extra intermediate flip hits offset part of the 16K deficit. Both arms scored 2/64 on the shift prompts at each length. This seed establishes zero contribution from persistence, leaving the cause of the DETAIL losses open. See "'`hegelkv/bench_suite.py:349-384` and `hegelkv/v4/run_track6.py:176-206`.

**Fix** — Separate native candidate and commit targets in the Track 6 adapter. Train OBSERVE prefixes as eligible using public record syntax, reserve direct authority for binding cues and calibrate key/value matching on native features. Log pending, three-way matches and persistence-driven commits by history. Require live persistence on held-out BBB and rejection of BAB before claiming transfer.

## P1 · Controls and reporting

- **Track 4 sham weights.** A row-, level- and degree-local permutation preserves class sizes, reciprocity and transitivity. Recipient weight slots stay fixed. At seed 1 on R3 OOD-512, 288/720 directed weights differed from their reverse. The sham arm consumes class IDs alone. Apply the same permutation to weight rows and edge parameters. Test weighted reciprocity. See `hegelkv/v4/track4_quotient_fiber.py:31-51,95-104,107-126,304-314`, `hegelkv/tests/test_v4_track4.py:184-214` and `workflow/03_meis_v4/reports/track4_build_report.md:22,30`.
- **Track 5 rank control.** Seed 419 H4 solved 128/128 paired 10b examples after one local-only step with exactly zero geometry parameter change. At 32 steps, disabling semantic reads and all gamma terms gave 0/128. Keeping the learned binding reads and adding `−2d(dᵀx)/‖d‖²` for the latest admitted same-key symbol change `d = new − old` restored 128/128 and 768/768 unrelated revision probes. Skip the correction when `d=0`. Add this `t5_causal_reflector` control before inferring rank-two necessity. A trained bilinear `t5_metric_tensor_h1` would test head count separately. The current H1 is additive. See `hegelkv/v4/track5_multihead_metric.py:105-131,187-207,235-241`, `hegelkv/tests/test_v4_track5.py:51-91` and `workflow/03_meis_v4/reports/track5_build_report.md:7-17,27-39`.
- **Track 6 coordinate shortcut.** Antipodes bound linear thresholds. A rule fitted only on training draws, `abs(cues[...,3]) < 0.69658923`, achieved 100% balanced accuracy on the eight reported Condition 7 scenes and 92.82% on 1,024 fresh scenes (seed 2000007). That rule falsely accepted noise in 16/16 streams. The model showed no such noise failures. Add an absolute-coordinate baseline and vary the surface rotation across matched train/test experiments. See `hegelkv/v4/track6_m3_revival.py:240-261,269-291`, `hegelkv/tests/test_v4_track6.py:158-193` and `workflow/03_meis_v4/reports/track6_build_report.md:28-40`.
- **Track 6 missing episode metric.** The runner reports event false writes (`alpha > 0`). Add `episode_false_commit_rate = (alpha[:, :1000] >= 0.5).any(-1).float().mean()` over polarity streams, excluding the flip. Full replay had 0/16 affected streams and 16/16 final commits across eight scenes. See `hegelkv/v4/run_track6.py:133-166`.

## Other forensic checks

- **Track 4.** The shared mean reads off-frontier redacted keys. Only offered slots receive scores and can win. Width is recorded before pruning and executed EDGE hops are counted. The portal toll is edge-only. Disabling it for rescoring changed 0/2,640 vertical scores and 144 edge scores on seed-1 R3 OOD-4096 (0.75 hops/query). Vertical `ovr=0` holds by construction. The runner exports the counter without asserting it. Step-one R3 fiber gradient norms for node output, A and t were 0.313, 0.524 and 0.147. Gate and role projection gradients became nonzero on step two. See `hegelkv/v4/track4_quotient_fiber.py:107-135,199-243`, `hegelkv/executor.py:1366-1379,1439-1440,1564` and `hegelkv/v4/run_track4.py:110-119`.
- **Track 5.** Initialization and forward ignore `gold_pages`, `archive.payloads`, `event_labels`, `template` and `context`. Seeds are disjoint and training excludes 10b and OOD. The fixed decoder and analytic −2 gains exploit the public symbol convention. Fresh orthogonal rule frames and shuffled pages work. Transfer to unknown dataset encoders is untested. Reordering whole probes exactly permuted scores. Swapping only `probe_mix` rows changed scores by up to 4.020 and preserved 128/128 paired successes. See `hegelkv/v4/track5_multihead_metric.py:112-131,172-214,222-251`, `hegelkv/v4/run_track5.py:31-34,68-82,90-149`, `hegelkv/tests/test_v4_track5.py:99-137` and `remapkv/benchmark.py:136-147,277-311,375-379`.
- **Track 6.** The gate receives public vectors only. `context`, `is_operative` and commit labels never enter inference. On eligible closed observations, committed `cusum_s` stays fixed while pending grows from zero to two entries. BAB breaks consecutive matching without immediately flushing the buffer. In synthetic replay, mean third-step persistence was 0 for BAB and 0.9991 for BBB. See `hegelkv/v4/track6_m3_revival.py:82-94,153-169,202-215,316-350`, `hegelkv/v4/run_track6.py:58-82,95-99,127-139` and `hegelkv/tests/test_v4_track6.py:183-193,213-238`.

## P2 · Merged test guards

**64 passed, 3 failed** across the three CPU suites. All failures compared sibling Wave 2 additions against `d308264`. Limit that auxiliary comparison to Wave 1 and retain the full `744ff24` guard. See `hegelkv/tests/test_v4_track4.py:380-383`, `hegelkv/tests/test_v4_track5.py:296-306` and `hegelkv/tests/test_v4_track6.py:317-322`.
