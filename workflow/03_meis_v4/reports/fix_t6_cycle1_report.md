# Track 6 cycle 1 · Native R2 persistence and Condition 7 controls

## Native R2

The [Tier-L audit](02_tierL_wave2_audit.md) (lines 20–34) found that direct probabilities exceeded 0.964 on every test OBSERVE. The native event loss also trained the eligibility head against durable commits. Both OBSERVE prefixes consequently received negative supervision. An early write or a rejected prefix left too little pending evidence for persistence.

The Track 6 adapter keeps the native event schedule and projects the key and cue from the preceding one and two causal hidden states, respectively. It uses the same offsets on every event in every arm and normalizes the projected value to unit length. The trigger sees redacted vectors only. The revived native direct head starts with bias −2 and zero weights on norm and impact. The eligibility head starts with zero output bias. The native Page threshold is 1.0 to account for the residual scale after churn. The synthetic threshold stays at 1.75.

After the public forward, the training loss balances authoritative updates, uncommitted observations, corroborated observations, foils and other valid events. It applies three binary cross-entropies.

- Public record syntax makes every OBSERVE and authoritative update eligible.
- Only authoritative updates supervise the direct path positively.
- Native event labels supervise pre-deadzone commitment. They admit binding updates and the third B of BBB.

An incompatible key or direction immediately drops the previous pending entry. BA retains only A, while BB retains both bounded shocks for Page replay. Closed gates preserve the committed state. At the default deadzone, a majority write requires at least 0.75 pre-gate probability. The revived native arms use the same pending eligibility cutoff of 0.75, including the soft-gate ablation. An exploratory 4K run with unnormalized values and a 0.5 cutoff produced 280 three-way matches for four BBB histories, including repeated background events. This motivated the final calibration. The seed-1 runs below are diagnostic replays after calibration.

Training and evaluation count valid events only. A persistence commit requires a three-way match, positive persistence, a slow gate of at least 0.5 and insufficient direct probability on that same prefix. BBB success requires the first majority write at observation three. BAB rejection requires no majority write across all three. The evaluator uses query cuts and history metadata for scoring after inference and reruns the identical public batch with only the persistence multiplier zeroed. Logit differences are absolute differences in final answer logits.

### Before and after

The audit and matched replay use seed 1, 100 updates at learning rate 0.002, four training pairs per update at length 4,096 and 16 test pairs per length. The requested smoke uses the CLI default learning rate of 0.0003 and four test pairs. Counts for the full arm come from `train_diagnostics` and the corresponding `eval_results` length.

| Run | OBSERVE entering pending | Positive persistence / valid events | Three-way matches | Persistence commits |
| --- | ---: | ---: | ---: | ---: |
| Audit training | 2/2,400 | 0/361,552 | unreported | 0 |
| Replay training | 1,721/2,400 | 1,545/361,552 | 1,545 | 346 |
| Audit 4K | 0/96 | 0/14,464 | unreported | 0 |
| Replay 4K | 80/96 | 16/14,464 | 16 | 15 |
| Audit 16K | 0/96 | 0/39,040 | unreported | 0 |
| Replay 16K | 80/96 | 16/39,040 | 16 | 15 |
| Default smoke training | 538/2,400 | 104/361,552 | 104 | 101 |
| Default smoke 4K | 21/24 | 4/3,616 | 4 | 3 |
| Short smoke 256 | 20/24 | 4/400 | 4 | 4 |

Training counts include background matches as the gate learns. There are only 400 BBB histories in 100 updates. On every reported test split, all three-way matches occurred on BBB, with zero BAB matches. Peak OBSERVE direct probability fell to 0.001532 in the matched replay and 0.112104 in the default 4K smoke.

| Evaluation | BBB commit | BAB reject | Max logit change | Mean logit change | Correct answers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Audit 4K | unreported | unreported | 0 | 0 | 20/320 |
| Replay 4K | 15/16 | 16/16 | 0.02184105 | 0.0001473734 | 28/320 |
| Audit 16K | unreported | unreported | 0 | 0 | 22/320 |
| Replay 16K | 15/16 | 16/16 | 0.02108192 | 0.0001358640 | 28/320 |
| Default smoke 4K | 3/4 | 4/4 | 0.00449562 | 0.0000141770 | 2/80 |
| Short smoke 256 | 4/4 | 4/4 | 0.00488067 | 0.0000408755 | 0/80 |

`native_persistence_ablation_logit_diff` reports the maximum, and the field with suffix `_mean` reports the mean. In the matched replay the maximum change on the two BBB shift prompts was 0.02109814 at 4K and 0.02108192 at 16K. BAB shift logits were identical under ablation in every test run. Each long evaluation had one BBB match below the majority threshold. End-to-end accuracy remains low, with 3/64 correct shift answers at each matched length. The ablation demonstrates an effect on predictions. The changes to the frontend and supervision prevent attributing the entire accuracy difference to persistence.

## Condition 7

Each scene draws a new orthogonal frame with distinct train and test seeds. Matched worlds, both polarities and all times share it. A common rotation mixes the two sign channels with a nuisance pair and preserves their joint dot product. The remaining nuisance axes rotate independently. No frame or class metadata enters the model.

The control searches every absolute coordinate, both threshold directions and all attainable splits of the Condition 7 training draws. It keeps tied values together, maximizes balanced accuracy and reuses the fitted rule on every held-out slice. On seed 1 with 100 steps, batch size 8 and eight evaluation scenes, the rule was `abs(cues[..., 5]) > 0.17985570430755615`.

| Held-out metric | Absolute-coordinate rule | Revived full |
| --- | ---: | ---: |
| Condition 7 balanced accuracy | 54.6875% | 100% |
| Condition 7 on 1,024 fresh scenes, seed 2000007 | 49.0234375% | 100% |
| Noise balanced accuracy | 56.05% | 100% |
| Polarity streams with any false commit | 16/16 | 0/16 |

The full arm made zero positive writes on 16,000 distractors, with zero Gram and slow-memory drift. All 16 flips committed, with a minimum slow gate of 0.956797. The episode metric uses `(alpha[:, :1000] >= 0.5).any(-1).float().mean()`, excluding each flip. After only two steps, every noise event still received a positive sub-majority write. That smoke had zero false majority commits and nonzero drift.

## CPU verification

Python bytecode and the pytest cache were disabled. No checkpoints or run logs were saved.

- `python3 -m pytest -q hegelkv/tests/test_v4_track6.py` passed all 25 tests in 25.28 s. The native test trains 24 steps at length 256 and evaluates four held-out pairs at 512. It checks authority against matched foils, four BBB persistence commits, zero BAB matches and zero ablation change on BAB shift queries.
- The frozen paths match `744ff24`. The auxiliary diff against `d308264` covers only Wave 1 tracks 1–3 and the package initializer. A simulated checkout without `.git` exercised the skip.
- Two additional 256-token CPU runs with one pair and two steps completed both updates and serialized finite JSON in BF16 and FP16.
- At seeds 1, 2 and 3, training for 24 steps at length 256 with learning rate 0.002 and batch size 2 gave 16/16 BBB commits and 16/16 BAB rejections per seed at length 512. BBB shift logit changes peaked at 0.00674248, 0.01136088 and 0.01072669 respectively. BAB shift changes were exactly zero.

### Reproduction

Each command ran with one PyTorch CPU thread. Wall time includes process startup and JSON output, measured with `time.perf_counter()`. Training and evaluation times come from the runner. Some commands ran concurrently.

```sh
python3 -m hegelkv.v4.run_track6 --suite r2_native --arm t6_m3_revived_full --steps 100 --eval-lens 4096 --device cpu
python3 -m hegelkv.v4.run_track6 --suite r2_native --arm t6_m3_revived_full --steps 100 --lr 0.002 --train-len 4096 --batch-size 4 --eval-episodes 16 --eval-lens 4096 16384 --seed 1 --device cpu
python3 -m hegelkv.v4.run_track6 --suite r2_native --arm t6_m3_revived_full --steps 100 --eval-lens 256 --device cpu
python3 -m hegelkv.v4.run_track6 --suite cond7_noise1000 --arm t6_m3_revived_full --steps 2 --device cpu
python3 -m hegelkv.v4.run_track6 --suite cond7_noise1000 --arm t6_m3_revived_full --steps 100 --batch-size 8 --eval-episodes 8 --device cpu
```

| Run | Wall (s) | Training (s) | Evaluation (s) | Last loss |
| --- | ---: | ---: | ---: | ---: |
| Native 4K, 100 steps | 264.017470 | 260.327760 | 1.269582 | 5.34089804 |
| Native matched 4K and 16K, 100 steps | 284.759811 | 260.527514 | 21.861538 | 4.33246660 |
| Native 256, 100 steps | 30.087238 | 27.601584 | 0.157796 | 5.35320139 |
| Condition 7, two steps | 3.540259 | 0.103817 | 1.030669 | 0.88691807 |
| Condition 7, 100 steps | 9.690779 | 5.957099 | 1.093710 | 0.02413283 |
