# Track 6 · M3 revival

## Implementation

- `hegelkv/v4/track6_m3_revival.py` implements the five arms, paired synthetic streams and native R2 adapter. The legacy arm runs the original `FourStageCUSUMTrigger` with frozen weights. All arms train the same type of frontend within each suite.
- `hegelkv/v4/run_track6.py` trains one arm and emits strict JSON to stdout or `--output-json`. Synthetic results are keyed by slice, native results by token length. Inapplicable slice diagnostics are JSON null.
- `hegelkv/tests/test_v4_track6.py` covers the hook, signed zeros, gradients, projection math, antipodes, label isolation, causal resumption, probe reversals, learned rejection and ten two-step train/eval combinations.
- `workflow/03_meis_v4/reports/track6_build_report.md` records the design and measurements. No checkpoints or run logs are part of the change.

The revived trigger scores context, pre-write support, response norm and guarded directional innovation with a 32-unit GELU MLP. It maintains a separate FP32 or higher Gram and adds `alpha * k kᵀ` only on a write. The diagonal arm evaluates the same matrix through its diagonal. The trigger reuses ReMapKV's support, innovation and deadzone functions and M3's counterfactual probe scoring.

Two pending observations retain normalized keys, value directions and bounded shocks. The trigger replays matching shocks through Page's recurrence for a possible third observation. A closed gate preserves the committed CUSUM, noise estimate, local prediction, Gram and slow memory bit for bit. Pending evidence can still change. The soft arm already advances the statistic on positive writes, so it skips replay. A local wrapper preserves signed zeros in the executor's native fast and slow updates.

## Parameter counts

The native executor uses width 64, state dimension 32 and two shells. The synthetic frontend is a trainable orthogonal projection from 16 to 32 dimensions. Counts include frozen weights.

| Arm | Trigger | Synthetic total | Synthetic trainable | R2 total | R2 trainable |
| --- | ---: | ---: | ---: | ---: | ---: |
| `t6_m3_legacy` | 142 | 654 | 512 | 134,337 | 134,195 |
| `t6_m3_no_deadzone` | 1,295 | 1,807 | 1,807 | 135,490 | 135,490 |
| `t6_m3_diag_gram` | 1,295 | 1,807 | 1,807 | 135,490 | 135,490 |
| `t6_m3_no_cusum` | 1,295 | 1,807 | 1,807 | 135,490 | 135,490 |
| `t6_m3_revived_full` | 1,295 | 1,807 | 1,807 | 135,490 | 135,490 |

## M3_Condition7_Noise1000

CPU, seed 1, 100 AdamW steps, learning rate 0.003, batch size 8, eight held-out scenes per slice. Each scene includes both cue polarities. The four training templates and four test templates per class come from disjoint halves of the ReMapKV surface bank. The generator negates the complete perturbed cue, including nuisance coordinates. Each class is centrally symmetric, giving the 75% population balanced-accuracy ceiling for a linear threshold. Context IDs and commit labels stay outside the model.

Each stream starts with one public binding. Training uses eight distractors and the flip from the end of the noise stream. Evaluation scans all 1,000 distractors before each flip, giving 16,000 distractor events. Strong assertions and foils share the same key and proposed value. Observations use weaker cues identical across the B,A,B and B,B,B histories. Preserving cue norm prevents the frontend from amplifying a weak observation into a direct assertion.

| Arm | Condition 7 balanced accuracy | Noise false-write rate | Gram drift | Slow drift | Spike false commits | Sustained commits | Support separation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy | 0.50 | 1 | 128.27777 | 0.51229 | 0 | 0 | 0.50 |
| No deadzone | 0.50 | 1 | 0.98509 | 0.30067 | 0 | 1 | 1 |
| Diagonal Gram | 1 | 0 | 0 | 0 | 0 | 1 | 0.50 |
| No CUSUM | 1 | 0 | 0 | 0 | 1 | 0 | 1 |
| Revived full | 1 | 0 | 0 | 0 | 0 | 1 | 1 |

Any positive slow gate counts as a write. All arms reached 100% noise flip recall, including those that wrote on every distractor. The full arm had 100% precision and 99.9001% sparsity on this slice. Drift measures the maximum absolute entrywise change before the flip. Legacy stores only a Gram diagonal. A commit requires a slow gate of at least 0.5. Sustained success requires the first commit at observation three. Support separation ranks the pre-write support of the established key above a correlated key of equal coordinate energy, with half credit for ties. The full and diagonal arms made the same binary admission decisions here despite their different support rankings.

## Native R2

Only the public batch enters `HegelKVExecutor`. Training uses the native answer, route and event losses. Scores require all valid answer slots to match. Binding covers both sides of the operative versus foil pair. Sustained covers the two shift queries on both histories, excluding the local and collateral queries. ABA uses the final flip query on ABA rows. The last query measures collateral accuracy. Write rate divides telemetry writes by eligible events. J_RT is peak joint route width.

An initial 32-step run at the native default learning rate of 0.0003 gave all arms 0/160 correct at 4K and 1/160 at 16K. The table shows a separate matched run from scratch with `--steps 100 --lr 0.002 --train-len 4096 --batch-size 4 --eval-episodes 16 --eval-lens 4096 16384 --seed 1 --device cpu`. Each arm completed 100 updates. Each length has 16 pairs and 320 queries. All entries except J_RT and token length are percentages.

| Arm | Tokens | Accuracy | Binding | Sustained | ABA | Collateral | Writes | J_RT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy | 4,096 | 7.8125 | 3.125 | 3.125 | 12.5 | 0 | 46.571 | 7 |
| Legacy | 16,384 | 7.8125 | 6.25 | 3.125 | 12.5 | 0 | 17.244 | 7 |
| No deadzone | 4,096 | 8.75 | 3.125 | 3.125 | 18.75 | 0 | 100 | 7 |
| No deadzone | 16,384 | 8.75 | 6.25 | 3.125 | 18.75 | 0 | 100 | 7 |
| Diagonal Gram | 4,096 | 6.25 | 3.125 | 3.125 | 6.25 | 0 | 46.114 | 7 |
| Diagonal Gram | 16,384 | 6.875 | 6.25 | 3.125 | 6.25 | 0 | 17.057 | 7 |
| No CUSUM | 4,096 | 7.1875 | 3.125 | 3.125 | 12.5 | 0 | 46.114 | 7 |
| No CUSUM | 16,384 | 7.1875 | 6.25 | 3.125 | 12.5 | 0 | 17.057 | 7 |
| Revived full | 4,096 | 6.25 | 3.125 | 3.125 | 6.25 | 0 | 46.114 | 7 |
| Revived full | 16,384 | 6.875 | 6.25 | 3.125 | 6.25 | 0 | 17.057 | 7 |

**Native R2 did not show an accuracy gain.** The full arm answered 20 and 22 queries correctly, compared with 25 at each length for legacy. All arms missed every foil, isolated-spike and collateral query. The native executor projects token features into event vectors, so the synthetic test's calibrated weak cues and repeated unit directions are not guaranteed on native R2. This single-seed comparison establishes the synthetic behavior and leaves native transfer unresolved.

## Verification

- `python3 -m pytest -q hegelkv/tests/test_v4_track6.py` passed all 23 tests in 17.50 seconds on CPU. Byte comparisons supplement `torch.equal` to detect changes to signed zeros. Python bytecode and pytest cache creation were disabled.
- `python3 -m pytest -q hegelkv/tests/test_m3_hegel.py hegelkv/tests/test_m3_vanilla.py` passed all 32 existing tests in 1.46 seconds. Additional CPU FP16 and BF16 smoke runs completed two updates for both legacy and full on both suites with finite JSON.
- Both smoke commands below completed two optimizer updates and passed JSON parsing and serialization with `allow_nan=False`. The last losses were 0.89492643 and 8.80926895, respectively. The full arm still wrote on all distractors at step two. R2 accuracy was 7.5% at each length on four pairs. These runs check execution before convergence.

```sh
python3 -m hegelkv.v4.run_track6 --suite cond7_noise1000 --arm t6_m3_revived_full --steps 2 --device cpu
python3 -m hegelkv.v4.run_track6 --suite r2_native --arm t6_m3_revived_full --steps 2 --device cpu
```

The original protected paths match `744ff24`. Earlier v4 tracks were added after that baseline and match the starting tree `d308264`. CPU peak VRAM is zero. CUDA execution was unavailable.
