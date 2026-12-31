# Wave 3 Track 8C probes

The runner `python3 -m hegelkv.v4.w3.run_t8c_probes` runs one probe and seed per invocation. The default seed is 401. All six modes validate their JSON with `assert_finite_json`.

## Track 5

The zero-training reflector decodes the noisy surface with the benchmark's fixed `_Q_CTX` rotation. It uses the two most recent distinct-value changes on admitted same-subject symbol bindings before each read. The double-precision Gram pseudoinverse acts on the raw semantic query. The causal binding channel is unchanged.

On CPU at seed 401, with 4,096 tokens, 128 pages, batch 8 and 128 pairs per condition, the reflector solved **128/128** Cond 10b pairs and **128/128** two-rule All-4 pairs. Correction ranks were 1 and 2 respectively. False writes were zero across all ten conditions. Correlated keys reached 75% paired accuracy.

All H4 arms retain the entity, relation and object inverse rotations, the page/symbol masks and the seen-symbol test. The frozen arm trains only admission. The other arms share signed random initial gains with magnitudes uniform on [0.5, 1.5]. The independent arm draws a separate orthogonal matrix for every head and projection. Reports include initial gains, rebind counts, per-head pre-clip gradient norms over `W_Q` and `gamma`, and effective rank before state clipping.

## Track 6

One native checkpoint supplies all three passes on each development tape. Gain 1.0 replays both shell gates, pending windows, waiting flags and matches from 0.15. Persistence off recomputes gates with persistence disabled and keeps slow memory unchanged. All passes retain the 0.8 fast rate. The report measures slow projections at the third observation and conditioned queries, paired BBB margins, argmax flips, fixes and regressions at prompts 6 and 7, and BAB and control effects. Intervals resample whole scenes.

The 24-update CPU fixture reproduced native logits exactly. Both BBB commits showed greater write-key norm growth at 1.0. A separate one-update smoke checked replay at 4,096 and 16,384 tokens. On 128 synthetic scenes with fixed eligibility, direct and value heads, three-match-only committed all weak triples and full Page committed none. Both accepted strong triples and rejected interleaving and spikes. Separate correlated-support ranking scored 1.0 for full Gram and 0.5 for diagonal.

## Verification and scope

`python3 -m pytest -q hegelkv/tests/test_w3_probes.py` passed all 14 CPU tests. The protected-path diff against `744ff24` was empty. The 200-update H4 and 300-update native sweeps for seeds 401–403 were not launched. These checks support no training extension or promotion decision.
