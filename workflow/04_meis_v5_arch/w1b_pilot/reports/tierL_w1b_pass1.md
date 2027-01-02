## VERDICT: `PASS_P0_ZERO`

No blocking scientific defect found in the Week-1b pilot training or natural inference paths. Three P1 findings remain, including incorrect aggregate budget accounting.

### Findings

| ID | Severity | File:Line | Concrete trigger and impact | Minimal surgical fix |
|---|---|---|---|---|
| L1-01 | P1 | `train_week1b.py:135–136,210–228` | The forecast combines one arm’s elapsed time with three times its remaining training estimate. At 96 updates and 5.5 s/update across all arms, ignoring elapsed overhead, it projects **2.803 GPU-h** against **3.097 GPU-h** combined. P7 can incorrectly pass. | Aggregate actual allocations and each arm’s remaining `t_75` estimate, plus remaining overhead, before the three-arm decision. |
| L1-02 | P1 | `train_week1b.py:234–268,273–275` | Intermediate `.opt.pt` checkpoints precede development evaluation. Resuming from step 64 after evaluation skips its recorded cost, peak VRAM and gates. A resumed 96-update canary can report `pilot_gates=None`. | Refresh checkpoint metadata after every scheduled development evaluation. |
| L1-03 | P1 | `arms.py:525–532,575–579,942–947` | On a natural C4 F1 bucket miss, default `forward_sample` overwrites the stage mean with `bind + bucket`. Batched training uses the three-stage mean including auxiliary fine CE. The pilot trainer is correct, but the single-sample loss has different semantics. | Retain joint NLL as a diagnostic in `extras` and expose the normalized stage loss consistently. Reconcile the legacy assertion at `test_backbone_and_causality.py:318–334`. |
| L1-04 | P2 | `arms.py:409,451,937–944,989–1003` | Per-row `.tolist()` and `int(argmax())` synchronize CUDA execution. C4 performs 144 ranking synchronizations plus 36 bucket selections per update. This creates a material throughput risk. | Batch routing decisions across rows if the charged canary exceeds its timing allowance. |
| L1-05 | P2 | `workflow/04_meis_v5_arch/w1b_pilot/run_codex_build.sh` (Git mode) | Outside-whitelist tracked change from `100644` to `100755`. No content difference. | Restore the original file mode before committing. |

### Checklist summary

| Item | Status | Verification |
|---|---|---|
| **1. Stage-wise route supervision** | **PASS** | `arms.py:485–525` correctly averages applicable training stages, suppresses artificial F2/F3 binding CE, preserves C2 binding CE and isolates C4 auxiliary fine scoring. See L1-03 for the diagnostic discrepancy. |
| **2. Eligibility and relational encoder** | **PASS** | `f3_atms_revision.py:162–181`, `arms.py:185–206,246–257,304–317,352–387,487–489` separate labels from policy. Relational attention sees opened headers only. Direct pointer retains its 16-terminal isolated-access restriction and 12.11% theoretical ceiling. C4 retains the permitted public directory summaries at `440–450`. |
| **3. NULL and NO_SUPPORT** | **PASS** | `arms.py:389–412,467–481,518–525,552–559,585–604,882–905` implement explicit NULL, competing-F2 exemption and correct teacher-routed values. Typed unsupported worlds have zero terminal CE gradient when NULL is the sole eligible action, as mathematically expected. Learned unsupported worlds supply competitive NULL supervision. |
| **4. Training, evaluation and budget** | **NOTE** | `train_week1b.py:26–117,148–167,238–244` implements the exact recipe, weights, independent denominators and development schedule. `eval_regime_s.py:443–506` correctly computes all requested event metrics. Budget and checkpoint bookkeeping require L1-01 and L1-02. |
| **5. Path consistency and whitelist** | **FAIL** | Shared routing, NULL scoring, row isolation and document masking are consistent by inspection (`arms.py:764–817,848–959,987–1025`). Single-sample loss semantics differ, and the worktree fails strict zero-drift verification. |

### Quantitative verification

- **Training:** 73 samples/update, including one 4,096-token FineWeb sequence and 72 synthetic worlds. Exactly `64 + 8 + 128 + 16 = 216` answer labels.
- **Loss weights:** `0.25 / 0.0 / 0.45 / 0.20 / 0.10 / 0.0`. Route and per-world validity means use 72 rows.
- **Development:** `split="dev"`, seed `202702`, 128 families, updates `[64,128,256,512]`. Each F3 tier contains 2,688 events, comprising 1,920 supported and 768 unsupported decisions. Balanced accuracy and revision subsets match the specification.
- **Throughput:** No obvious retained computation graph across microbatches. Each reader development pass nevertheless executes 13,440 F3 routing calls and 160 sequential capacity probes (`eval_regime_s.py:443–454,519–529,614–621`).

### Scope and limitations

Confirmed branch `meis-v5-hegel-attention`, HEAD `4533ae7`. `git diff --stat 4533ae7` reports five tracked files, 509 insertions and 489 deletions, including L1-05. Both new whitelisted Python files are untracked, alongside 16 untracked workflow artifacts whose authorship cannot be established from the diff.

This was a read-only source audit. No files were modified and no compute jobs were launched. Actual BF16 parity, bitwise resumed-training equivalence, peak VRAM and the **5.273 s/update** threshold remain unmeasured.