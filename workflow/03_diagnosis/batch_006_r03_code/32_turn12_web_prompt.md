Please respond strictly in **English**.

**Turn-12 Milestone Closure & Ruling Request — Stage B Repair Canary #2 (`Causal Subject Key-Latch`) Forensic Post-Mortem & Turn-11 §7 Stop-Loss / Paper-Framing Sign-Off**

- **Repository / Branch / Pushed HEAD**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv` · pushed HEAD `c72a203d0d0bfe07f7115a783a1dd044d7116e13` (on top of Stage A `e945d6e` and Stage B Canary #1 + Latch Repair `766cc2f`).
- **Attached Dossier**: `workflow/03_diagnosis/batch_006_r03_code/32_stageB2_latch_canary_and_turn12_closure.md` (full verified tables, SHA-256 provenance across both GPU runs, 4-cut state margins, latch telemetry, and per-example JSONL `R2` crossed-update LAST-vs-FIRST forensic audit).
- **Integrity Verification**: All 5 frozen files (`core.py`, `phase2_benchmark.py`, `rope_adapter.py`, `stage0a_benchmark.py`, `stage0a_runner.py`) verified bit-for-bit unchanged; `prefix_kv_immutable = True`; sealed `test` split remains **0% exposed**.

### Delta Since Turn-11 (`CONDITIONAL GO`)
1. **Stage A (`e945d6e`)**: Isolated `nope_router.py` + `nope_router_runner.py` + `test_nope_router.py` (`107/107` tests) passed independent read-only Codex Tier-L audit + fix + delta re-audit (`P0=0, P1=0`).
2. **Stage B0 Prompt Oracle (`766cc2f`)**: Original `18.75%` / Turn-11 neutral `34.38%` @ 4K (`100/101` errors `"1234"`), `9.38%` @ 16K (`83/89` errors `"1234"`) -> locked `--reader-mode copy` per Turn-11 §5.2 (`<95%`).
3. **Stage B Canary #1 (`seed 81`, `--no-key-latch`, `init_bias=-4.5`, `766cc2f`)**: `a4_wy` reached `66.4%` @ 4K / `59.4%` @ 16K-ZS (`0.0 pp` filler drop `M_I->M_B` & `M_D->M_F`), but collapsed to `unrelated=12.5%`, `J4=0.0%`, `crossed_both=0.0%`; `a4_innov` & `a2_gdn` dead-gate stalled (`0.0%`); `query_blind` hit `45.3%` (`J4=0.0%`).
4. **One Permitted Repair (`766cc2f`, `151/151` CUDA+CPU tests)** + **Stage B Repair Canary #2 (`c72a203`, `seed 81`, `--key-latch`, `init_bias=-3.0`, `sparse_warmup=250`)**:
   - **Verdict: `STAGE B REPAIR #2 FAILED` -> Turn-11 §7 Hard Stop-Loss Activated (zero open-ended sweeps, zero Stage C/D compute burn).**
   - `a4_wy` reached `59.4%` @ 4K and **`75.0% (24/32)` @ 16K-ZS** (`68.8%` `copy_gen`, `81.2%` genuine redirect, `90.9%` rebind retention, `0.0 pp` filler loss over 16K); `a4_innov` escaped the dead-gate plateau (`33.6%` @ 4K, `40.6%` @ 16K) and learned the **exact intended latch profile** (`latch_project=0.411`, `latch_vault=9.87e-8`); `query_blind` hit `57.8%` @ 4K / `46.9%` @ 16K; `a2_gdn (b=9.5)` stayed stalled (`0.0%`, best `5.5%`).
   - **YET EVERY LEARNED ARM STILL COLLAPSED TO `J4 = 0.0% (0/128)` AND `crossed_both = 0.0% (0/64)` AT BOTH 4K & 16K**:
     - Per-example JSONL audit proves **rank-1 single-slot overwrite collapse** across every arm: `p_nat == p_unrel` on `93.0%–99.2%` of pairs; `p0 == p1 == p2` on `93.4%–99.2%` of crossed queries; `M_I` retrieves strictly the second-listed entity on `init_page` (`96.9%–99.2%`); on crossed updates `a4_wy` hits **`p0(LAST) = 72.1%` vs `p0(FIRST) = 0.0%`** and **`p1(LAST) = 75.0%` vs `p1(FIRST) = 0.0%`**; `unrel | target_right = 0.0%–3.9%`; training `ma100_ce = 0.78–0.82` matches `query_blind = 0.778`.
     - Retroactively, this also downgrades Probe 4c (`57.8%` @ 4K / `40.6%` @ 16K, `unrelated = 27%–32%`) to single-slot evidence only (not proven multi-entity associative addressing).

### Three Concrete Decisions Requested
1. **Formal Stop-Loss & Code-Hub Closure**: Do you ratify closing the Regime 2 `NoPEPageRouter` preservation-repair line now (per Turn-11 §7) and declaring `code_stage_complete` to hand off to `paper-writing-relay`?
2. **Immediate Paper Handoff vs. One Tiny (`<15 min`) Frozen-Feature Geometry Check**: Should we close Code Hub immediately on our current irrefutable Stage B ledger, OR run at most one tiny non-sweep geometry diagnostic on the frozen layer-12 cache (e.g., raw entity-noun cosine similarity & `q_pool` boilerplate concentration) before locking the wording of the Regime 2 boundary section?
3. **Top-Venue Paper Framing & Mandatory Claim Boundaries**: Please stress-test our proposed two-regime manuscript framing (Centerpiece: ratified Native Co-Trained Phase II 5-seed `residual_contention` + `M1–M4`, Quality/Mechanism scope only; Pretrained Boundary Chapter: two-level diagnostic progression on frozen `Qwen2.5-1.5B-Instruct` isolating frozen-backbone entity-key orthogonalization — rather than filler forgetting or KV immutability — as the remaining barrier) and enumerate exact claim boundaries / mandatory disclosures for our `Claims-Evidence Matrix`.
