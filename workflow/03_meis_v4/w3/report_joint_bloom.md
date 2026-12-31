# Wave 3 Track 8B · Joint-address residual Bloom

Implemented all eight packed R5 arms in `hegelkv/v4/w3/joint_bloom.py` and the single-arm runner `python3 -m hegelkv.v4.w3.run_t8b_joint`. Training and evaluation have separate seeds. All arms share V_AK initialization, the two-page budget, the paired generator and the R5 goal loss.

The parser checks aligned record framing and passes only visible, complete entity–relation pairs to the encoder. The soft reference uses Track 3B pooling on those same fields to exclude values. Deletion rebuilds ancestor unions from surviving leaves. U and J use the same hash plane, parameter count, hard bit count and 0.1 public membership loss.

| Sketch | Inference bytes per node |
| --- | ---: |
| Original soft-128, FP32 | 512 |
| T256, H256, U, J | 32 |
| Exact1024 | 128 |

The conditional arms rank the empty set, four singletons and six pairs subject to both budget limits. Training rewards measure additional grounded goals over the empty set using training labels after routing. A cached base requires a matching paid G1 record and a valid dependency stamp. Each preference starts with a fresh read cache.

The JSON reports peak resident sketch bytes, cumulative directory writes and cumulative vertical sketch reads plus separately itemized shortlist bytes. Physical charges come from the trace before cache remapping. Carried pages count distinct attachments of reused views. DB, BO and DO identify newly purchased target pairs, STOP means zero new pages and OTHER covers singletons and misses. The reducer checks 105 pairs on all 15 settings and refits the best pair for each whole-scene bootstrap draw. Only the first seven settings enter `delta_H`.

## CPU verification

- All 24 Track 8B tests passed, including two training steps and finite JSON for every arm. Together with Track 3B, 41 tests passed.
- Two-step J_A and Exact1024 runs trained at 4,096 and evaluated two development pairs at both lengths with seed 401. Exact1024 had zero false positives among 7,836 absent query–node comparisons at 4,096 and 32,340 at 16,384. These counts include the repeated goals and cuts.
- The protected diff against `744ff24` was empty. CUDA was unavailable. CPU smoke tests used FP32 and do not establish promotion or replace the 24-fit FP16 discovery sweep.
