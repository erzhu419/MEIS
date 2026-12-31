# MEIS v4 Wave 3 · Worker `w3_joint` (Track 8B · R5 Joint-Address Residual Bloom)

Please work and respond strictly in **English**.

## Mission
Implement Wave 3 Track 8B (R5 Joint-Address Residual Bloom + Exact-1024 Public Address Bitmap Ceiling + Conditional Preference-Weighted Allocator + Exact 105-Pair `dH15` Reducer), per `workflow/03_meis_v4/attachments/MEIS_v4_wave3_dispatch.md` (§T8 and §8B).

Inspect (read-only!) `hegelkv/v4/track3b_moe_curvature.py`, `hegelkv/v4/run_track3b.py` (especially lines 190–240 for `delta_H`!), `hegelkv/bench_suite.py` (around lines 660–710 for R5 generator), and `hegelkv/v4/w3/contracts.py`.

## Exclusive File Ownership (DO NOT edit any other files!)
Create ONLY:
1. `hegelkv/v4/w3/joint_bloom.py`
2. `hegelkv/v4/w3/run_t8b_joint.py`
3. `hegelkv/tests/test_w3_joint_bloom.py`
4. `workflow/03_meis_v4/w3/report_joint_bloom.md`

## Hard Boundaries
- ZERO edits to `remapkv/`, `paper*/`, `phase*/`, `hegelkv/{interface.py,__init__.py,modules/,quotient/,sota_bench/,executor.py,train_eval.py,r6_qwen_adapter.py}`, existing `hegelkv/v4/*.py`, or `hegelkv/v4/w3/{__init__.py,contracts.py}`.
- Verify `git diff --name-only 744ff24 -- remapkv paper* phase* hegelkv/interface.py hegelkv/__init__.py hegelkv/modules hegelkv/quotient hegelkv/sota_bench hegelkv/executor.py hegelkv/train_eval.py hegelkv/r6_qwen_adapter.py` is empty before committing.
- Strictly zero private-byte, value, nibble, gold-span, or preference leakage into archive sketches!

## Exact Requirements

### 1. `hegelkv/v4/w3/joint_bloom.py`
- **Redacted public-header-only parser**: parses `(entity_idx, relation_idx)` strictly from complete, causally visible public record headers (excluding values, nibble tokens, gold spans, role metadata, cut-ineligible records, and preference!). Apply identical completeness & visibility masks before ancestor bitwise OR; support recomputing affected ancestors on deletion.
- **Logical 256-bit sketch family** (plus soft-128 & exact-1024 ceiling):
  - `original_soft128`: existing soft-128 Bloom baseline (reference).
  - `T256`: tokenwise sparse 256-bit code (4 active bits per token, max/OR across tokens — reproduces the `(e,r') + (e',r) -> false match (e,r)` collision!).
  - `H256`: 8 deterministic public joint hashes `H_256(e, r)` into 256 bits.
  - `U`: 4 deterministic joint hashes in 128 bits + 128-bit learned unbound residual (2 active bits per token via ST top-k, matched capacity/occupancy/hard forward sparsity to `J`).
  - `J`: 4 deterministic joint hashes in 128 bits + 128-bit learned **4-hot bound residual** from `MLP([e_emb, r_emb, e_emb * r_emb])` with shared query/record weights and straight-through top-4 training (hard packed bits at inference!).
  - `Exact1024`: zero-training exact public address bitmap (`16 * entity_idx + relation_idx`, 1,024 bits = **128 bytes/node** ceiling!).
- **Public subtree-membership loss** (coefficient `0.1`) for `U` and `J`: 1 positive + 2 hard negatives per available parent (explicitly including crossed-pair `(e, r')+(e', r) -> query (e, r)` and wrong-relation negatives!).
- **Conditional preference-weighted marginal-utility allocator (`-A` arms)**:
  - Removes mandatory hard detail reservation!
  - Fixed shortlist of 4 candidate pages; enumerates at most 6 two-page sets plus feasible smaller sets; picks feasible set maximizing predicted preference-weighted marginal utility conditioned on valid cached dependencies (trained strictly on counterfactual set rewards from training scenes, no extra inference reads!).
- **All 8 R5 arms**: `original_soft128`, `T256`, `H256`, `U`, `J`, `Exact1024`, `H256_A`, `J_A`.
- **Exact 105-pair `dH15` reducer**:
  - Recompute `dH15 = HV(P_15) - max_{0 <= i < j < 15} HV({p_i, p_j})` enumerating **ALL 105 pairs** from `by_preference_15` accuracy triples!
  - Scene-cluster bootstrap helper (`bootstrap_dh15`, resampling whole scenes with both cuts, both worlds, and all 15 preferences intact, recomputing best pair inside each bootstrap sample!).
  - Charge newly paid physical pages before reuse remapping separately from carried cached evidence; log `DB`, `BO`, `DO`, `STOP` by preference, cold cut, and post-edit cut.
  - Charge exact persistent, build, and read bytes per sketch type.

### 2. `hegelkv/v4/w3/run_t8b_joint.py`
- Clean CLI: `--arm`, `--train-len 4096`, `--eval-lens 4096 16384`, `--steps 800`, `--batch-pairs 4`, `--eval-pairs 128`, `--train-seed 401`, `--eval-seed 401`, `--lr 0.002`, `--grad-clip 1.0`, `--amp fp16`, `--device`, `--bootstrap-reps 200`, `--output-json`.
- Decoupled `--train-seed` and `--eval-seed`.
- Logs subtree false-positive rate by depth, page hits by role, `floor`, `HV7`, `HV15`, exact 105-pair `dH15`, bootstrap CI, `byte_counts` (persistent/build/read), cold vs post-edit cut metrics, action distribution (`DB`/`BO`/`DO`/`STOP`), newly paid vs carried pages.
- Validate output with `assert_finite_json`.

### 3. Tests (`hegelkv/tests/test_w3_joint_bloom.py`)
Must pass 100% on CPU:
- **Address-collision fixture**: node containing `(e, r')` and `(e', r)` produces a false positive on query `(e, r)` under `T256` tokenwise sketch, **0 false positives under `Exact1024`**, and reduced false positives under `H256`/`J`!
- **Private-byte & future-edit mutation invariance**: mutating hidden/value/nibble/future-cut bytes leaves all public sketches (`T256`, `H256`, `U`, `J`, `Exact1024`) strictly identical (`0 diff`).
- **Exact 105-pair `dH15` reducer**: unit test verifying all `C(15,2) = 105` pairs are checked (including a crafted fixture where the best pair lies beyond the first 7 preferences so legacy 7-pair `delta_H` gives the wrong answer!).
- **Paid-page & carried-evidence audit** + scene-bootstrap determinism test.
- **Byte budget verification**: `Exact1024` persistent node size == 128 bytes; `T256`/`H256`/`U`/`J` packed size == 32 bytes (256 bits).
- Tiny 2-step CPU CLI smoke for `T256`, `H256`, `U`, `J`, `Exact1024`, `J_A` producing valid finite JSON.

## Completion
1. Run `python3 -m pytest -q hegelkv/tests/test_w3_joint_bloom.py` and confirm 100% PASS.
2. Verify protected paths `0 diff vs 744ff24`.
3. Write concise English summary to `workflow/03_meis_v4/w3/report_joint_bloom.md`.
4. Commit all owned files on your branch `w3/joint-bloom` (do NOT merge or push).
