# Independent Tier-L Forensic Audit — Wave-2.5

**Commit verified:** `meis-v3-hegel-kv @ 8d6fe5fc80cae723c416ab0886bdba96c58fc96f`

**Result:** Zero P0 blockers identified. Tracked source files match the audited commit. No files modified.

## 1. Audit findings

All file paths below are relative to `hegelkv/`.

| Area | Status | Exact file:line evidence |
|---|---|---|
| Private-byte redaction and pointer copy | PASS | `executor.py:837–848,1612–1651,1664–1709` |
| `mode_gate`, `use_copy`, `match_bias` | PASS | `executor.py:1497–1506,1677–1702` — public features and redacted availability masks only |
| Public arithmetic and paid evidence | PASS | `executor.py:85–143,200–348,1042–1048,1491–1496` |
| Frozen neutral archive isolation | PASS | `executor.py:827–835,1063–1083,1094–1096` |
| R3 compact and R5 packed target isolation | PASS | `bench_suite.py:118–128,458–465,605–608,683–723` |
| Dev scene and compact tuple disjointness | PASS | `bench_suite.py:344–359,763–780` |
| R6 gold isolation and excluded pages | PASS | `r6_qwen_adapter.py:193–217,254–294` |
| All 13 arms share frontend, reader and arithmetic | PASS | `baselines.py:6–13`, `train_eval.py:222–262`, `executor.py:764–798,1483–1511` |
| M2 bounded, bidirectional, causal postings | PASS | `modules/m2_hegel.py:229–234,247–295,314–339` |
| M2 revocation and overflow accounting | PASS | `modules/m2_hegel.py:283–287,679–709,720–726,769–788`, `executor.py:1119–1122` |
| M4 permutation and standalone scaffold | PASS | `modules/m4_hegel.py:213–234,248–261`, `train_eval.py:258–262`, `executor.py:497–524` |
| M5 exact `[2,32]` physical budget | PASS | `modules/m5_hegel.py:199–211,292–298`, `executor.py:1290–1307,1409–1419` |
| M5 public G0 reservation | PASS | `modules/m5_hegel.py:107–113,247–252,281–285,319–336` |
| M5 bounded 22-set enumeration | PASS | `modules/m5_hegel.py:22,90–95,253–258` |
| Joint route peak reporting | **P1** | `executor.py:1351–1358,1456` — pre-deduplication width can be understated |
| Reverse-bound beam-parent alignment | PASS | `executor.py:31–33,1232–1239,1286–1288,1462–1476` |
| REINSTATE closing-token timing | PASS | `executor.py:867–883,944–956` |
| Ordered revision fold, RC-9 | PASS | `executor.py:969–1013,1099–1111` |
| Single-edge counterfactual and D/F controls | PASS | `executor.py:57–82,263–279,1909–1927`, `train_eval.py:507–537,627–642` |
| Frozen `remapkv/` boundary | PASS | `git diff 38f1fa8..HEAD -- remapkv/` — empty |
| Frozen interface boundary | PASS | `git diff be880fa..HEAD -- hegelkv/interface.py` — empty |

## 2. Independent verification

- **440 CPU tests passed**, two CUDA-only tests skipped, six CLI/checkpoint cases deselected.
- **140 mixed-precision CPU smoke cases** completed with finite losses and gradients.
- Private-byte permutations preserved routing, memory, gate inputs and record selection across all 13 arms and both vocabulary encodings.
- Compact arithmetic replay matched all 2,400 crossed-world answers and both corresponding counterfactuals when supplied complete purchased evidence.
- Synthetic R6 checks passed at 4K and 16K across all four planned arms.
- A forced beam-parent reordering correctly rejected the excessive reverse-bound path.

## 3. Non-blocking findings

**P1 — Route width telemetry.** A 4K compact M6 probe at seed 202 ranked 24 valid candidates and reported 22. Record the maximum before duplicate pruning at `executor.py:1351`. Physical budgets remained intact, and the 128-token width envelope was unaffected.

**P1 — Native R3 coverage.** Partial final archive pages can make evidence inaccessible at length 512 (`bench_suite.py:480–492`, `executor.py:1061–1064`). Observed in 48/2,400 scheduled short-training scenes and zero sampled 4K/16K dev scenes. Compact R3 is aligned.

**P1 — Split qualification.** All dev scenes are disjoint. Native R3 deliberately retains the full OOD tuple bucket, allowing tuple overlap with dev. Compact R3 guarantees tuple separation (`bench_suite.py:353–355,740–742,763–766`).

**P2 — R6 legacy allowance.** `r6_qwen_adapter.py:258–261` retains an obsolete `0.1 × beam` allowance. The physical one-page cap remains enforced.

**Interpretation:** `ic_edge_single` genuinely measures logical AB/BE permission sensitivity. Direct permission-token replay produced identical counterfactual logits with unchanged D/F controls. This metric alone cannot establish dependence on learned physical edge traversal.

GPU execution and the real Qwen checkpoint were unavailable locally. The verdict covers source integrity and the completed CPU verification.

**No P0 fix is required before launch.**

VERDICT: PASS_P0_ZERO