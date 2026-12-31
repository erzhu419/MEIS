# Wave 3 Cycle-1 Surgical Fix · Worker `w3_fix_t8` (P0-01 + P1-01 + P2-03)

Please work and respond strictly in **English**.

## Mission
Fix the single Wave 3 Tier-L P0 plus P1-01 and P2-03 from `workflow/03_meis_v4/w3/reports/01_tierL_wave3_audit.md` cleanly and minimally.

## Exclusive File Ownership (DO NOT edit any other files!)
Edit ONLY:
1. `hegelkv/v4/w3/run_t8b_joint.py`
2. `hegelkv/v4/w3/joint_bloom.py`
3. `hegelkv/tests/test_w3_joint_bloom.py`
4. `hegelkv/v4/w3/run_t8a_shadow.py`
5. `hegelkv/tests/test_w3_shadow_portal.py`

## Hard Boundaries
- ZERO edits to `remapkv/`, `paper*/`, `phase*/`, `hegelkv/{interface.py,__init__.py,modules/,quotient/,sota_bench/,executor.py,train_eval.py,r6_qwen_adapter.py}`, or any other file outside the 5 listed above.
- Verify `git diff --name-only 744ff24 -- remapkv paper* phase* hegelkv/interface.py hegelkv/__init__.py hegelkv/modules hegelkv/quotient hegelkv/sota_bench hegelkv/executor.py hegelkv/train_eval.py hegelkv/r6_qwen_adapter.py` is empty before committing.

## Exact Fixes Required

1. **P0-01 (`hegelkv/v4/w3/run_t8b_joint.py:175–182`)**:
   - Currently computes `d: fp / max(1, absent)` which reports depth-0 `0/0` as `0.0` (fictitious specificity!).
   - Fix to: `d: (fp / absent if absent else None)` while preserving raw count fields untouched.
   - Update `hegelkv/tests/test_w3_joint_bloom.py` (around line 332) to explicitly assert `None` at depths with `absent == 0` (e.g. depth 0 on `Exact1024`) and `0.0` at depths with `absent > 0`.

2. **P1-01 (`hegelkv/v4/w3/joint_bloom.py:553–572, 623–642`)**:
   - Currently `do_without_cached_base` checks `cached_hits[:, :, 1:, 1].any(2)` (which includes a BASE attached only to a reused G1, even when a non-conditional fresh G2 path never injects that BASE!).
   - Fix: record a per-request `base_available_to_g2` flag directly from the actual reader inputs supplied to fresh G2 (including cached BASE ONLY when actually injected by `ConditionalAllocator`!). Compute `do_without_cached_base` from `base_available_to_g2` while continuing to report carried G1 evidence independently.
   - Add a regression test in `hegelkv/tests/test_w3_joint_bloom.py` reproducing the non-conditional `Exact1024` G2 case (where G1 has carried BASE, fresh G2 does NOT receive BASE, and `do_without_cached_base` MUST be `True`).

3. **P2-03 (`hegelkv/v4/w3/run_t8a_shadow.py:162–169`)**:
   - In the R3-specific block (empty private-query subset), set `metrics["private_accuracy"] = None` (matching `metrics["pg_hit_rate"] = None`).
   - Add a unit test check in `hegelkv/tests/test_w3_shadow_portal.py`.

## Verification & Commit
1. Run `python3 -m pytest -q hegelkv/tests/test_w3_joint_bloom.py hegelkv/tests/test_w3_shadow_portal.py` — MUST pass 100%.
2. Verify protected diff against `744ff24` is empty.
3. Commit ONLY the 5 owned files (whichever were modified) on branch `w3/fix-t8`. Do NOT merge or push.
