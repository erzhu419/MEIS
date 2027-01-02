# Codex Harness Prompt — Worker W3: Regime S Trainer, Evaluator, Aggregator, and Smoke Tests

**Language Policy**: Write all code, comments, tests, and your final report strictly in **English**.

**Role**: Implement the complete MEIS v5 Week-1 Regime S training runner (`meis_v5/train_regime_s.py`), comprehensive evaluator (`meis_v5/eval_regime_s.py`), paired statistical aggregator (`meis_v5/aggregate_regime_s.py`), and end-to-end tiny smoke tests (`tests/v5/test_train_eval_smoke.py`).

## File Whitelist (STRICT — DO NOT EDIT ANYTHING OUTSIDE THIS LIST)
- `meis_v5/train_regime_s.py` (create)
- `meis_v5/eval_regime_s.py` (create)
- `meis_v5/aggregate_regime_s.py` (create)
- `tests/v5/test_train_eval_smoke.py` (create)

Do NOT touch `meis_v5/config.py`, `meis_v5/contracts.py`, `remapkv/`, `hegelkv/`, `paper*/`, `phase*/`, or `workflow/`.

## Exact Interfaces Provided by W1 & W2 (Match Exactly!)
- `meis_v5.config`: `ModelConfig`, `TrainConfig`, `SLOTS_12`, `get_slot`, `ALL_ARMS`, `count_backbone_params`.
- `meis_v5.contracts`: `BatchSample`, `ForwardOutput`, `MemoryContext`, `StructuredRecord`, `ATMSGraphSpec`.
- `meis_v5.arms`: `build_model(arm: str, cfg: ModelConfig) -> nn.Module` exposing:
  - `model.forward_sample(sample: BatchSample, ablation: str | None = None, payload_budget: int | None = None, force_expansion: bool = False, replay_raw_ids: bool = False) -> ForwardOutput`
  - `model.count_params() -> dict[str, int]`
- `meis_v5.backbone`: chunk-local encoder supports `replay_raw_ids=True` for Gate G1 equivalence.
- `meis_v5.data_mix`: `RegimeSDataMixer(data_dir: str | None, cfg: ModelConfig, train_cfg: TrainConfig, seed: int, allow_synthetic_text_for_unit_test: bool = False)` exposing:
  - `mixer.next_sample(seq_len: int, step: int) -> BatchSample`
  - `mixer.get_val_text_batches(split: str, seq_len: int, n_batches: int) -> list[BatchSample]` (`split` in `{"fineweb_val", "wikitext103_val"}`)
- `meis_v5.benchmarks.f1_binding`: `generate_f1_eval_set(split: str, n_families: int, cfg: ModelConfig, seed: int) -> list[BatchSample]` (and `make_f1_isolated_access_set`, `simultaneous_access_ceiling`).
- `meis_v5.benchmarks.f2_interference`: `generate_f2_eval_set(split: str, n_families: int, cfg: ModelConfig, seed: int) -> list[BatchSample]`.
- `meis_v5.benchmarks.f3_atms_revision`: `generate_f3_eval_set(split: str, n_families: int, tier: str, cfg: ModelConfig, seed: int) -> list[BatchSample]`, `make_c3_capacity_sweep(...)`.

Note: Inside `train_regime_s.py`, `eval_regime_s.py`, and `aggregate_regime_s.py`, use clean lazy imports inside functions if needed so unit tests can mock or run tiny configs cleanly without downloading datasets. Actually, keep standard direct imports matching the exact signatures above — and make sure `test_train_eval_smoke.py` provides tiny local adapters/fixtures if W1/W2 aren't merged yet inside this isolated worktree! (IMPORTANT: In this isolated worktree, `meis_v5/arms.py` and `meis_v5/data_mix.py` do NOT exist yet; test your modules with lightweight stub/fake fixtures inside `tests/v5/test_train_eval_smoke.py` without creating any stub files in `meis_v5/`!)

## Detailed Implementation Requirements

### 1. `meis_v5/train_regime_s.py`
CLI args: `--slot-id` (optional, resolves arm+seed from `SLOTS_12`), `--arm`, `--seed`, `--data-dir`, `--out-dir`, `--ckpt-dir`, `--resume-from`, `--updates` (default `512`), `--seq-len-stage1` (`2048`), `--seq-len-stage2` (`4096`), `--stage1-end-update` (`128`), `--global-tokens-per-update` (`32768`), `--hot-canary` (runs `96` updates at `stage2_seq_len` for thermally saturated pricing!), `--grad-checkpoint-upper`, `--tiny`, `--eval-every` (e.g. `0` = final only, or list), `--keep-opt-ckpt` (default `False` — deletes `.opt.pt` right after final eval completes cleanly to save disk!).
- Optimizer & Schedule: AdamW (`lr=6e-4 -> 6e-5` cosine, `beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1`, `grad_clip=1.0`, `warmup=32`). `bf16` autocast when CUDA + BF16 supported (FP32 on CPU tiny smoke).
- Multi-component normalized loss:
  `L = 0.50 L_text + 0.25 L_synth_ntp + 0.25 L_answer + 0.10 L_route + 0.05 L_valid + 0.05 L_counterfactual`
  - `L_text`: NTP cross-entropy on `kind == "text"` samples.
  - `L_synth_ntp`: NTP cross-entropy on synthetic samples (all non-ignored tokens).
  - `L_answer`: cross-entropy restricted to `answer_mask` tokens.
  - `L_route`: `out.route_loss` when present.
  - `L_valid`: `F.binary_cross_entropy_with_logits(out.valid_logits, out.valid_targets)` when present.
  - `L_counterfactual`: symmetric KL / MSE on answer logits between `(sample, cf_sample)` **strictly when `sample.cf_preserves_answer` is True**!
  - Respect `routing_warmup_updates=64` & `forced_expansion_during_warmup=True` (`force_expansion=(step <= routing_warmup_updates)`).
  - Never divide by 0 when a component is absent in a microbatch; normalize cleanly across the update's gradient accumulation steps.
- Telemetry & Safety:
  - Track component gradient norms & pairwise cosine similarities at updates `{1, 32, 64, 128, 256, 512}` (or final step if fewer).
  - Sample GPU NVML / `torch.cuda.max_memory_allocated` & `max_memory_reserved`, plus `nvidia-smi` temp/power/SM clock at canary/periodic checkpoints. Fail loudly with diagnostic if `NaN`/`Inf` loss occurs!
  - Track per-update wall seconds & `tokens/s`, specifically computing `final_32_tokens_per_sec` (thermal-saturated pricing metric for hot canary!).
  - Emit `SCHEDULEURM_PROGRESS: step/total ...` lines flushed to stdout.
  - Atomic checkpoint save (`tmp -> os.replace`) with model weights, optimizer state, RNG states, step, elapsed seconds; clean `--resume-from` support.
  - Automatically invoke `evaluate_model(...)` on final checkpoint, save `<out_dir>/<slot_id>_result.json` (self-contained JSON matching `aggregate_regime_s.py`), save lightweight `<ckpt_dir>/<slot_id>_final_model.pt`, and remove heavy `.opt.pt` unless `--keep-opt-ckpt` is passed!

### 2. `meis_v5/eval_regime_s.py`
Exports `evaluate_model(model, cfg, data_dir, seed, arm, slot_id, train_meta, n_eval_families=512, n_text_batches=16, allow_synthetic_text=False, quick_smoke=False) -> dict[str, Any]` AND CLI entrypoint.
Computes and stores in the returned JSON:
- `lm_eval`: `fineweb_val_loss`, `fineweb_val_ppl`, `wikitext103_val_loss`, `wikitext103_val_ppl`, plus **boundary-stratified NLL** buckets (`"0-3"`, `"4-7"`, `"8-15"`, `"16-31"`, `"32-63"`).
- `gate_g1_replay`: max abs diff & mean abs diff between gathered training-graph path and `replay_raw_ids=True` physical raw-ID replay (pass flag `< 5e-3` BF16 / `< 1e-5` FP32).
- `f1_binding`: greedy exact-match accuracy (with per-family boolean list for paired bootstrap!) on `std`, `reord`, `depth3_4`, `isolated_access` (comparing against analytical ceiling `31/256 = 0.1211`), and `no_binding` shuffled/ablated control.
- `f2_interference`: greedy exact-match accuracy & per-family lists on `M1`, `M2`, `M3`, `M4`, `M5`, `M6` (invariance rate = fraction unchanged under competitor value replacement!), `M7` (responsiveness rate = fraction changed correctly under authority swap!), `D_m = M5 - M4`, mean `distractor_sensitivity`, mean `diff_lambda`.
- `f3_atms`: `typed_tier` and `learned_tier` per-family accuracy, `stale_exposure_count`, `collateral_invalidation_count`, `circular_trap_pass_rate`, `surviving_proof_pass_rate`, `restoration_pass_rate`, `aliasing_detection_rate`, plus `c3_chi_sweep` (`N`, `info_bits`, `state_bits`, `chi`, `acc`).
- `ablations`: `no_binding`, `lww`, `no_quarantine`, `shuffle_proofs`, `force_k16`, `oracle_route`, `payload_budget_2`.
- `systems`: `params_dict`, `state_bits`, `local_kv_mib_4k`, `peak_vram_mib`, `eval_16k_ok`, `eval_32k_ok` (graceful OOM catch recording `"oom"` rather than crashing final JSON!), `train_wall_sec`, `final_32_tokens_per_sec`, `gpu_model`, `gpu_uuid`, `peak_temp_c`.

### 3. `meis_v5/aggregate_regime_s.py`
CLI (`python3 -m meis_v5.aggregate_regime_s --results-dir <dir> --out-md <md> --out-json <json> [--overhead-gpu-h 4.0] [--n-boot 10000] [--seed 501]`):
- Loads all available slot JSONs (expects `12/12` for full matrix; handles partial subsets gracefully flagging `MISSING`).
- Computes **family-clustered paired bootstrap 95% CIs** (`10,000` resamples over `family_id`!) and **exact paired two-sided McNemar/sign tests with Holm-Bonferroni correction** across the registered primary contrasts:
  - `c4_rtr vs direct_ptr` (F1 std, reord, isolated)
  - `c4_rtr vs c2_fixed` (F1 std, reord, isolated)
  - `c4_rtr vs c1_diff` (F2 M4, M5-M4 recovery `R_m`)
  - `c4_rtr vs c1_sparse` (F2 M4, M5-M4 recovery `R_m`)
  - `c4_rtr vs c3_loglinear` (F1, F2, F3)
  - `local4_swa12 vs full_causal` (Gate G2 FineWeb-Edu PPL ratio)
- Evaluates **Gates `G0–G7`** and **F1/F2/F3 kill-switches** explicitly (including `R_m` uninformative flag when `ordinary_gap < 5 pp`, and one-sided 95% upper bound `~0.58%` when `0/512` errors!).
- Reconciles GPU-hours: `H_total = H_overhead + sum(T_i / 3600)`.
- Writes crisp, publication-grade Markdown scoreboard (`02_regime_s_scoreboard.md`) + structured JSON (`02_regime_s_summary.json`).

### 4. `tests/v5/test_train_eval_smoke.py`
Pytest tests (zero warnings under `pytest -W error`, using self-contained lightweight stubs inside the test file so it passes cleanly in this isolated worktree without touching `meis_v5/`!):
1. `test_train_resume_and_opt_cleanup`: Tiny training for 4 steps -> atomic save -> resume to 6 steps -> verify final result JSON schema + `.opt.pt` removed.
2. `test_eval_schema_and_oom_safety`: Runs `evaluate_model` with stub tiny model covering LM boundary buckets, G1 replay, F1/F2/F3, all 7 ablations, and `16K/32K` fields.
3. `test_aggregate_paired_bootstrap_holm_and_gates`: Feeds synthetic 12-slot JSONs into `aggregate_regime_s.py`, verifies exact Holm correction, paired bootstrap CIs, `G0–G7` verdicts, GPU-h reconciliation, and non-empty Markdown/JSON outputs.

## Verification Command
`python3 -m pytest -W error -v tests/v5/test_train_eval_smoke.py`
Report exact files created and exact pytest summary.
