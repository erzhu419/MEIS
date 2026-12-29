# Independent Read-Only Tier-L Pre-Stage-D Freeze Audit (Option A — Strict Unmodified 35-Checkpoint Freeze on `seeds 91–95`)

Respond strictly in English. You are an independent **read-only** forensic auditor (`gpt-6.3-astra @ ultra`). Do NOT modify any files.

## Mission
Audit the completed **Stage C** artifacts and the **35 frozen Stage D Phase-1 primary checkpoints + 5 copy readers** (`seeds 91–95`) BEFORE single-shot sealed `test` unlock, per Turn-13 §6.4 and the user's explicit authorization of **Option A** (keep `seeds 91–95` strictly unmodified without cherry-picking `s91`).

## Exact Audit Scope
1. **Frozen Assets & Code Integrity**:
   - Verify all 5 frozen files (`remapkv/core.py`, `remapkv/phase2_benchmark.py`, `remapkv/regime2/rope_adapter.py`, `remapkv/regime2/stage0a_benchmark.py`, `remapkv/regime2/stage0a_runner.py`) match their exact expected SHA-256 hashes.
   - Verify `git diff --name-only -- remapkv` is empty.
2. **Stage C Continuation Gate & All 10 Stage C Ledgers (`16,704` rows)**:
   - Re-run `python3 -m remapkv.regime2.kvbind_eval_gates --stage stageC --jsons remapkv/runs/regime2_stageC/primary/s82/stageC_s82.json remapkv/runs/regime2_stageC/primary/s83/stageC_s83.json remapkv/runs/regime2_stageC/primary/s84/stageC_s84.json --reference-s81-dir remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/kvbind_stageBplus_s81_v4` (without writing files!) and confirm `stageC: PASS` (`169/169` checks, `0` failed, `0` overlap across `s82–84` and vs `s81`) matches `remapkv/runs/regime2_stageC/stageC_gates_summary.json`.
   - Independently call `verify_report(path, "stageC")` on all 7 Stage C Mechanism Pack reports (`mech_additive/s{82,83,84}`, `mech_exch_only/s{82,83,84}`, `mech_length_reader/s82`).
3. **Stage D Phase-1 Frozen Inventories (`remapkv/runs/regime2_stageD/s{91,92,93,94,95}/ckpt/`)**:
   - Verify ZERO `test` split exposure (`mode == "train"`, `split == "dev"`, `example_count == 0`, `doc_hashes == {}`, no sealed test rows anywhere under `remapkv/runs/regime2_stageD/`).
   - For EVERY seed `91..95`:
     - Verify `train_manifest.json` locked `stageD_train` settings, `implementation_sha256` matching live `remapkv/regime2/{nope_router,nope_router_runner,kvbind_router,kvbind_runner,kvbind_eval_gates}.py`, `frozen_files_sha256`, and identical `model_weight_sha256` across all 5 seeds.
     - Physically load and hash ALL 35 final primary checkpoints (`arm_<arm>_final.pt`), ALL 5 `copy_reader.pt`, and ALL 5 `shared_init.pt` — verifying exact file SHA-256 and tensor SHA-256 against `train_manifest.json`!
     - Verify strict cross-seed uniqueness of `train_manifest_sha256`, `shared_init_sha256`, `copy_reader_sha256`, and all 35 final checkpoint SHAs across `s91..s95`.
     - Verify `gradients_finite == True`, `frozen_projections_immutable == True`, `copy_reader_lengths == [4096]*60`, and matching `presentation_order_sha256` across all 7 arms within each seed.
   - Confirm transparent documentation of `s91`'s genuine pre-freeze `dev` optimization saddle (`a4_wy/a4_innov val_ce = 2.583, val_J4 = 0%`, while `s92–95` hit `100%` `val_J4` and `a2_gdn` hits `93.75–100%` across `5/5` seeds) under Option A (unmodified preregistered freeze; zero seed cherry-picking).
4. **Tests**:
   - Verify `PYTHONDONTWRITEBYTECODE=1 pytest -q remapkv/tests/test_kvbind.py -o cache_dir=/tmp/pytest_pre_stageD` passes `32/32`.

## Output Format
1. **Verdict**: State strictly **`PASS_P0_ZERO`** if zero P0 evaluation-validity, fairness, or split-isolation defects exist, OR **`HOLD_P0_FOUND`** if any P0 blocker is found. *(Important for machine parser in `kvbind_eval_gates.py`: if passing, do NOT include the string `FAIL_P0_FOUND` anywhere in the report!)*
2. **Verification Matrix** (5 frozen files, Stage C `169/169`, 10 Stage C ledgers, all 35 Stage D final checkpoints + 5 copy readers + 5 shared inits, cross-seed uniqueness, zero `test` exposure, pytest `32/32`).
3. **Disclosed Pre-Freeze Observations** (including `s91` `dev` saddle under Option A).
4. **Exact Commands & SHA-256 Digests Verified**.
