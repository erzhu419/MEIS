Please respond strictly in **English**.

**Turn-8 Milestone Review (Path A Track 1 Complete + Regime 2 Stage 0A v4.1 Pretrained `Qwen2.5-1.5B-Instruct` Canary Diagnosis)**

- **Repository / Branch / Pushed HEAD**: `https://github.com/erzhu419/MEIS` · branch `meis-v2-concentric-kv` · pushed HEAD `597f970587c09cad7e2596a85cf2e8626ca8c45b` (all Track 1 `M1–M4` ledgers, Stage 0A v4.1 audited code `8c433e1`, official 32-pair pretrained verification JSON, and all 12 4-arm 4K/16K pretrained canary JSONs are pushed to GitHub).
- **Attached Dossiers**:
  1. `05_plan_fidelity_and_integrity_audit.md` — full Path A Plan-Fidelity audit, Track 1 `M1–M4` ledgers, Stage 0A v4.1 engineering/pretrained verification (`100% @ 4K / 93.75% @ 16K` oracle, `805/805` CUDA tests, `P0=0`), 4K (`250` & `600` steps) + 16K (`350` steps) 4-arm pretrained canary tables, and the **constant-`M` collapse** diagnosis (`zero_state_delta = +45.3 pp @ 4K / +34.4 pp @ 16K`, YET `state_shuffle_delta = +1.56 pp @ 4K / 0.00 pp @ 16K`!).
  2. `06_track1_mech_pack_summary.md` — compact standalone Track 1 summary (`M4 +9.51 pp @ 16K η=0`, `M1 A2-DZ` closes only `7.2%–22.1%`, `M2` 80/80 confirmation checkpoint lower-tail $m_{\text{other}}$ confirmation, `M3` `CVA-clean 48.42%`).

### What We Need From You in Turn-8
Please act as our ruthless yet constructive Senior Area Chair and Solution Architect:

1. **Track 1 (`M1–M4`) Sign-Off**: Confirm whether all four Turn-7 Phase-II attribution threats are now closed cleanly for the manuscript, and flag any subtle residual caveat we must disclose.
2. **Audit Our Two Stage 0A Good-Drift Adaptations**: (a) Page-0 Attention Sink free + all-28-layer sparse routing & factorized adapters (`0.24%` param / `0.26%` online FLOP / `0.54%` recurrent request FLOP parity), empirically required because frozen `Qwen2.5-1.5B` collapsed to `0%–10%` oracle under 4-layer sparse; (b) `lambda_kl = 0.0` default because frozen `dense_frozen` scored only `3%–34%` on indirect revisions.
3. **Root-Cause Diagnosis & ≥2 Concrete Solution Paths for Regime 2 Constant-`M` Collapse**:
   - We deliberately PAUSED before burning 14h on the locked 24-shard Stage 0A pilot because our 4K (`600` steps) and 16K (`350` steps) real pretrained canaries showed static `attuner_qlora` beating `remapkv` (`64.1%` vs `56.2%` @ 4K; `40.6%` vs `34.4%` @ 16K) AND `remapkv` suffering **constant-`M` collapse** (`zero_d = +45.3/+34.4 pp` vs `shuf_d = +1.56/0.00 pp`), alongside universal `unrelated` accuracy collapse (`95% → 9–33%`).
   - Evaluate our three hypothesized causes — **(1)** update directives currently sit 100% inside `local_window = 512` (so frozen 28L Qwen2.5 hands static `attuner_qlora` the resolved slot directly via dense local attention!), **(2)** `BLOCK = 32` mean-pooling from frozen layer 12 blends official+rejected notices and single-path `_Read` forces `M` to carry static query calibration instead of dynamic revisions, and **(3)** no unrelated-preservation mixture during training.
   - Give us **≥2 concrete, falsifiable next-step options** (explicitly contrasting: **Option A** Remote out-of-window updates in Stage 0A + sharper writer/static+state reader decomposition + preservation training; **Option B** Local-window preservation-constrained Pareto frontier; **Option C** Direct Stage 0B LongMemEval/NoLiMa test vs principled stop-loss criteria for frozen-1.5B transfer) and issue an explicit recommendation with exact canary kill-switches before we launch the next experiment!
