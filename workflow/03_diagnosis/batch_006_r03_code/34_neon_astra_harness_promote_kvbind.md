# Neon Surgical Harness Contract — Promote CausalKVBind-W16 into Production `remapkv/regime2/` (Turn-13 CONDITIONAL GO)

Respond strictly in English.

## 1. Mission & Context
Turn-13 `6.3 Astra Pro` review (`workflow/03_diagnosis/batch_006_r03_code/33_web_turn13_diagnosis.md`) issued **`CONDITIONAL GO`** to reopen Regime 2 (`Qwen2.5-1.5B-Instruct`, 100% frozen backbone, 100% immutable prefix KV) as a positive Two-Regime ReMapKV manuscript, subject to promoting `CausalKVBind-W16` from the immutable historical pilot (`remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/scripts/pilot_causal_kvbind_full.py`) into standalone production modules under `remapkv/regime2/` with upgraded baselines, decay/reader diagnostics, strict train/eval separation, and full unit/replay tests before Stage C (`seeds 82–84`, fresh dev) and Stage D (`seeds 91–95`, locked sealed `test`).

Read these reference files first before writing code:
- `remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/scripts/pilot_causal_kvbind_full.py`
- `remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/scripts/pilot_dualstream_crossed.py`
- `remapkv/regime2/nope_router.py`
- `remapkv/regime2/nope_router_runner.py`
- `workflow/03_diagnosis/batch_006_r03_code/33_web_turn13_diagnosis.md` (Sections 1.2, 2.2, 3, 4, 5, 6)
- `workflow/03_diagnosis/batch_006_r03_code/attachments/turn13/Turn13_KVBind_Readback.py`

## 2. STRICT File Whitelist & Frozen-Asset Invariant
Create **ONLY** these 4 new files:
1. `remapkv/regime2/kvbind_router.py`
2. `remapkv/regime2/kvbind_runner.py`
3. `remapkv/regime2/kvbind_eval_gates.py`
4. `remapkv/tests/test_kvbind.py`

**HARD BAN**: Do NOT modify ANY existing file anywhere in the repository! In particular, all 5 frozen files MUST keep these exact SHA-256 hashes:
- `remapkv/core.py`: `11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76`
- `remapkv/phase2_benchmark.py`: `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`
- `remapkv/regime2/rope_adapter.py`: `a806360fac1b2e386d20c93296e8a0383fc29210950eff8ec9a44d87c3a70215`
- `remapkv/regime2/stage0a_benchmark.py`: `c2ac3348fbaa227cf96cbc0c90f7dd5aa570af3969a4404589d0f08d45658c18`
- `remapkv/regime2/stage0a_runner.py`: `56e7a96fce7ac452b26a1acb6b677aad6ac1649b5eabf0d0d6e3bcc24a5704f6`
Also do NOT modify `nope_router.py`, `nope_router_runner.py`, or any historical pilot script under `remapkv/runs/`.

## 3. Detailed Module Specifications

### Module 1: `remapkv/regime2/kvbind_router.py`
Standalone production `KVBindRouter(nn.Module)` (no dead inherited Stage-B latch/residual parameters) supporting:
- `PRIMARY_ARMS = ("a4_wy", "a4_innov", "a2_gdn", "a3_residual", "slot_memory", "query_blind", "c0_static")`
- `DIAGNOSTIC_ARMS = ("a4_additive",)`
- `ALL_ARMS = PRIMARY_ARMS + DIAGNOSTIC_ARMS`
- `PRIVATE_PREFIXES = frozenset({"stats", "decay_net", "decay_bias", "res_up", "res_log_beta", "K_slot", "V_slot", "slot_write_log_scale", "slot_read_log_scale", "q_const"})`

Exact architecture & math:
1. **Shared core** (initialized identically in fixed deterministic order for all arms):
   - `W_ent = nn.Linear(hidden, d_state, bias=False)` (`orthogonal_`, `requires_grad_(False)`)
   - `W_addr = nn.Linear(hidden, d_state, bias=False)` (`orthogonal_`, `requires_grad_(False)`)
   - `gate_net = _mlp(hidden, 64, 1)` with `nn.init.normal_(gate_net[-1].weight, std=0.02)`
   - `gate_bias = nn.Parameter(torch.tensor(float(init_bias)))` (default `init_bias=-3.5`)
   - `bind_qk = nn.Linear(hidden, 2 * d_bind, bias=False)` (default `d_bind=32`)
   - `bind_kk = nn.Linear(hidden, 2 * d_bind, bias=False)`
   - `bind_log_scale = nn.Parameter(torch.tensor(math.log(4.0)))` (clamped `exp().clamp(1.0, 12.0)`)
   - `rel_pos_bias = nn.Parameter(torch.zeros(2, window))` (default `window=16`)
   - `q_pool = _mlp(hidden, 64, 1)`
   - `page_prior = _mlp(hidden, 32, 1)`
   - `log_scale = nn.Parameter(torch.tensor(math.log(6.0)))` (clamped `exp().clamp(1.0, 64.0)`)
   - `static_q = nn.Linear(d_state, d_state, bias=False)` (`zeros_`)
   - `tau_tok = 0.15`
   - `_streams(packed)`: split `[h12, h0]` along last dim, cast to `W_ent.weight.dtype`, return `_rmsnorm(control), _rmsnorm(identity)`.
   - `_bind(h, identity)`: exact strictly-causal QK-Norm local window `[t-W+1, t]` matching `CausalKVBindDualRouter._bind` in `pilot_causal_kvbind_full.py` (exact numerical equivalence when loaded with matching weights).
   - `encode_archive_addresses(archive)` and `score_pages(...)`: exact match to `CausalKVBindDualRouter` (returning `logits`, or `(logits, r.norm(dim=-1))` when `return_read_norm=True`, or `(logits, q_hat)` when `return_query=True`).
2. **Arm-specific recurrence & readout**:
   - **`a4_wy`** (prespecified primary): exact `core.mode_w_chunk_wy(M, G, keys.mT, values.mT, alpha, max_frob_norm=16.0)`.
   - **`a4_innov`**: `self.stats = nn.Linear(3, 1, bias=False)` (`zeros_`), exact `core.admission_signals(M, G, keys.mT, values.mT, support="diagonal")` added to `logits`, then `core.mode_w_chunk_wy(..., max_frob_norm=16.0)`.
   - **`a4_additive`** (matched additive associative memory, Turn-13 §2.2): NO extra parameters; identical binder/gate/prior/init/schedule as `a4_wy`; chunk update in FP64 with identical chunk-boundary Frobenius projection `16.0`:
     `M = core.frobenius_project(M.double() + (values.double().mT * alpha.double().unsqueeze(-2)) @ keys.double(), 16.0).to(M.dtype)`.
   - **`a2_gdn`** (Turn-13 §4): `self.decay_net = _mlp(hidden, 32, 1)`, `self.decay_bias = nn.Parameter(torch.tensor(float(gdn_decay_bias)))` (default `9.5`); `decay = (self.decay_net(h).squeeze(-1) + self.decay_bias).sigmoid()`, exact `exact_gdn_chunk_wy(M, G, keys.mT, values.mT, alpha, decay, max_frob_norm=16.0)`.
     - Support `decay_override: str | None = None` in `_scan`, `build_state`, `build_state_with_cuts`:
       - `None`: native learned `decay`
       - `"one"`: `torch.ones_like(decay)` ($\gamma_t \equiv 1.0$)
       - `"init_bias"`: constant tensor filled with `torch.sigmoid(torch.tensor(float(self.gdn_decay_bias), device=h.device, dtype=h.dtype))` ($\gamma_t \equiv \sigma(b_0)$)
       - Raise `ValueError` for invalid `decay_override` or if set on non-`a2_gdn` arm.
     - Store `self.last_decay` (detached CPU/GPU float32 tensor `(B, T)` when `record_telemetry=True` or support `return_decay=True` cleanly without breaking `nope_router_runner._route_pair` which calls `router.build_state_with_cuts(..., return_latch=True)`!). Keep `build_state_with_cuts(writer_hidden, cut_positions, *, return_latch=False, decay_override=None, return_decay=False)` fully compatible with `nope_router_runner._route_pair`! Also set `self.last_mean_alpha` and `self.last_decay_tensor` (detached `(B, T)` on `a2_gdn`, `None` otherwise) so runner can inspect decay cleanly without a second scan!
   - **`a3_residual`** (Turn-13 §3.2 MANDATORY ALIGNED RESIDUAL):
     - `self.res_up = nn.Linear(d_state, hidden, bias=False)` initialized with exact aligned orthonormal copy `self.res_up.weight.data.copy_(self.W_addr.weight.T)`.
     - `self.res_log_beta = nn.Parameter(torch.zeros(()))` (`beta = self.res_log_beta.exp().clamp(1e-3, 1e3)`, init `1.0`).
     - In `_read_query(q_hat, pooled, M, zero_state)`:
       - `r = torch.zeros_like(M[..., 0, :])` if `zero_state` else `(M @ q_hat.unsqueeze(-1)).squeeze(-1)`
       - `z = _rmsnorm(pooled)`
       - `ur = self.res_up(r)`
       - `beta = self.res_log_beta.exp().clamp(1e-3, 1e3)`
       - `z_prime = z + beta * _rmsnorm(ur)` (Note: when `zero_state=True`, `r == 0`, `ur == 0`, `_rmsnorm(ur) == 0`, so `z_prime == z`, strictly world-independent!)
       - `r_a3 = core.signed_norm(self.W_addr(_rmsnorm(z_prime)))[0]`
       - Record detached diagnostics on `self.last_a3_stats` (when not `zero_state`): `beta`, `pre_norm_ratio` (`||ur|| / ||pooled||`), `post_norm_ratio` (`||beta * _rmsnorm(ur)|| / ||z||`), and `cosine_to_r` (`cosine_similarity(r_a3, core.signed_norm(r)[0])`).
   - **`slot_memory`** (Turn-13 §3.1 MANDATORY TEMPERATURE-CORRECTED CHUNK-ASSIGNED EMA):
     - `self.K_slot = nn.Parameter(torch.empty(n_slots, d_state))` (orthogonal init if `n_slots <= d_state`, else normalized random)
     - `self.V_slot = nn.Parameter(torch.zeros(n_slots, d_state))`
     - `self.slot_write_log_scale = nn.Parameter(torch.tensor(math.log(slot_init_scale)))` (default `slot_init_scale=8.0`)
     - `self.slot_read_log_scale = nn.Parameter(torch.tensor(math.log(slot_init_scale)))` (default `slot_init_scale=8.0`)
     - `_write_slots(K, V, keys, values, alpha)`:
       - `s_w = self.slot_write_log_scale.exp().clamp(1.0, 64.0)`
       - `affinity = s_w * (K @ keys.mT)` (NO `/ sqrt(d_state)`!)
       - `w = affinity.softmax(-2) * alpha.unsqueeze(-2)`
       - Exact chronological EMA within chunk: `keep = 1 - w`, `total = keep.prod(-1, keepdim=True)`, `suffix = F.pad(keep[..., 1:].flip(-1).cumprod(-1).flip(-1), (0, 1), value=1)`, `writes = w * suffix`, return `F.normalize(total * K + writes @ keys, dim=-1), total * V + writes @ values`.
     - Read in `_read_query`:
       - `s_r = self.slot_read_log_scale.exp().clamp(1.0, 64.0)`
       - `K, V = M.chunk(2, dim=-2)`
       - `weights = (s_r * (K @ q_hat.unsqueeze(-1))).softmax(-2)`
       - `r = (weights.mT @ V).squeeze(-2)`
   - **`query_blind`**: `self.q_const = nn.Parameter(torch.eye(1, d_state).squeeze(0))`, ignores question completely (including NaN-question invariance).
   - **`c0_static`**: zero state, returns `self.static_q(q_hat)`.
3. **Helpers in `kvbind_router.py`**:
   - `shared_init_sha256(router)`
   - `copy_shared_init(master, router)`: copies all shared tensors by value AND for `a3_residual` explicitly sets `router.res_up.weight.data.copy_(router.W_addr.weight.T)` so `U_0 = W_addr^T` uses the exact shared `W_addr`!
   - `state_accounting(router)` returning `dict(readable_scalars, total_state_scalars, aux_support_scalars, description)` (e.g., `a4_wy/a2_gdn/a3_residual/query_blind/a4_additive`: `readable = d_state**2, total = d_state**2`; `a4_innov`: `readable = d_state**2, aux_support_scalars = d_state**2, total = 2 * d_state**2`; `slot_memory`: `readable = 2 * n_slots * d_state, total = 2 * n_slots * d_state`; `c0_static`: `0`).
   - `param_count_breakdown(router, shared_count)`.
   - `arm_diagnostics(router)` returning arm-specific learned scalars (`a3_beta`, `slot_write_scale`, `slot_read_scale`, `gdn_decay_bias`, `bind_scale`, `log_scale_exp`, `gate_bias`).

### Module 2: `remapkv/regime2/kvbind_runner.py`
Production CLI runner (`python -m remapkv.regime2.kvbind_runner ...`) enforcing ALL Turn-13 §6.1–6.4 gates:
1. **Startup Frozen-File SHA-256 Verification**:
   - Hardcode `FROZEN_FILE_SHA256` for the 5 frozen files and verify all 5 on disk before running (raise `RuntimeError` on mismatch). Record verified digests in report JSON.
2. **Fresh Phase-Specific RNG Namespaces**:
   - `--phase` (default `"stageC_dev"`, choices or free slug validated non-empty; presets set defaults: `stageC` -> `stageC_dev`, `stageC_exch_only` -> `stageC_exch_only`, `stageC_mech` -> `stageC_mech`, `stageD_train` -> `stageD_test`, `stageD_eval` -> `stageD_test`, `smoke` -> `smoke`).
   - `phase_namespace_seed(phase, seed, namespace)`: `int.from_bytes(hashlib.sha256(f"kvbind_v1/{phase}/{seed}/{namespace}".encode()).digest()[:8], "big") >> 1`. Completely disjoint from legacy `nope/{seed}/{namespace}` and prior `ns82` stress tests!
3. **Separate Entry Points & Fail-Closed Protocol Presets**:
   - `--mode`: `train`, `eval`, `train_and_eval`
   - `--preset`: `custom`, `stageC`, `stageC_exch_only`, `stageC_mech`, `stageD_train`, `stageD_eval`
     - `stageC`: `arms=PRIMARY_ARMS`, `split=dev`, `seq_len=4096`, `n_cache=800`, `train_mix=mixed`, `steps=1200`, `batch_size=2`, `val_pairs=16`, `val_crossed=8`, `eval_pairs=128`, `crossed_pairs=64`, `eval_16k_pairs=64`, `crossed_16k_pairs=32`, `copy_steps=60`, `eval_checkpoints="final,best"`, `gdn_decay_clamps=True`, `reader_diagnostics=True`.
     - `stageC_exch_only`: `arms=("a4_wy",)`, `split=dev`, `seq_len=4096`, `n_cache=800`, `train_mix=exchangeable`, `steps=1200`, `batch_size=2`, `val_pairs=16`, `val_crossed=0` (ZERO crossed validation — fixes P1-02!), `eval_pairs=128`, `crossed_pairs=64`, `eval_16k_pairs=64`, `crossed_16k_pairs=32`, `copy_steps=60`, `eval_checkpoints="final"`.
     - `stageC_mech`: `arms=("a4_additive",)`, `split=dev`, `seq_len=4096`, `n_cache=800`, `train_mix=mixed`, `steps=1200`, `batch_size=2`, `val_pairs=16`, `val_crossed=8`, `eval_pairs=128`, `crossed_pairs=64`, `eval_16k_pairs=64`, `crossed_16k_pairs=32`, `copy_steps=60`, `eval_checkpoints="final"`.
     - `stageD_train`: `mode=train`, `arms=PRIMARY_ARMS`, `split=dev` (train uses `train` split, val uses `dev` split — ZERO `test` access!), `seq_len=4096`, `n_cache=800`, `train_mix=mixed`, `steps=1200`, `batch_size=2`, `val_pairs=16`, `val_crossed=8`, `copy_steps=60`.
     - `stageD_eval`: `mode=eval`, `arms=PRIMARY_ARMS`, `split=test`, `eval_pairs=256`, `crossed_pairs=128`, `eval_16k_pairs=128`, `crossed_16k_pairs=64`, `eval_checkpoints="final"`, `gdn_decay_clamps=True`, `reader_diagnostics=True` (REQUIRES `--unlock-sealed-test` AND `--ckpt-dir`!).
   - **NO silent panel-count caps** (never `min(32, ...)`!). Fail closed if any required eval panel count is missing or negative, or if `stageD_eval` / `--split test` is invoked without `--unlock-sealed-test` or in `train`/`train_and_eval` mode!
4. **Hardened Cache Key & Zero-Disk Option**:
   - If `--cache-dir` is `None`, build train/val cache in memory (zero disk writes).
   - If `--cache-dir` is given, cache key MUST include: `model_path`, `model_revision_sha256` (SHA-256 of `config.json` + `model.safetensors.index.json` / `tokenizer_config.json` when local dir exists, else `"tiny"`), `tokenizer_sha256`, `generator_sha256` (SHA-256 of `stage0a_benchmark.py` and `nope_router_runner.py`), `feature_builder_sha256` (explicit version + mask constants `"v1/0000/XXXX"` + hash of `_writer_ids`/`_archive_ids`/`_prefill` contract), `phase`, `seed`, `seq_len`, `n_cache`, `train_mix`, `val_pairs`, `val_crossed`.
   - Verify cache key + manifest digest + feature tensor SHA-256 on cache hit (fail closed on mismatch).
5. **Checkpoint Persistence, Resume & Weight Immutability (`--ckpt-dir`)**:
   - In `train` / `train_and_eval`:
     - Save `shared_init.pt` (state dict of master `a4_wy` at step 0) and record `shared_init_sha256` (matching file hash and tensor hash).
     - Save `copy_reader.pt` (state dict of 60-step 4K-only `copy.adapters`) and record `copy_reader_sha256` and `copy_reader_losses`.
     - For each arm: save `arm_<arm>_final.pt` (exact step `args.steps` weights) and (if `val` best step != `args.steps`) `arm_<arm>_best.pt`.
     - Save `train_manifest.json` after each completed arm (atomic temp-file replace) so `--resume` skips completed arms cleanly after verifying on-disk `.pt` SHA-256!
   - In `eval`:
     - Load `train_manifest.json`, `shared_init.pt`, `copy_reader.pt`, and requested `arm_<arm>_<ckpt>.pt` files from `--ckpt-dir`; verify EVERY loaded file's tensor SHA-256 matches `train_manifest.json` before AND after evaluation (fail closed on any mismatch!).
6. **Fixes P1-01 & P1-02**:
   - `val_crossed == 0` works cleanly everywhere (no `torch.stack([])` crash; `val_crossed_*` are `None`; diagnostic best selection uses `(val_joint4, -val_ce)` when `val_crossed == 0`).
   - `balanced_routing` is computed INSIDE EVERY `pair` panel summary dict (`eval_4k`, `eval_16k`, `best_eval_4k`, `best_eval_16k`) from THAT checkpoint's exact predictions, tagged with `checkpoint` and `checkpoint_sha256`.
   - `final` is always the primary checkpoint; `best` (when evaluated in `stageC`) is stored cleanly under `best_*` and explicitly marked `diagnostic_only: true`.
7. **GDN Decay Telemetry & Inference-Time Decay-Clamp Diagnostic (`--gdn-decay-clamps`)**:
   - During training of `a2_gdn`: at steps `{50, 250, 500, 750, 1000, 1200}` (and `args.steps` for short smoke tests), collect `gamma_t` over the validation set (or current step batch at step 50) and record `mean, min, max, q05, q25, q50, q75, q95, sat_one_frac` (`(gamma >= 1.0 - 1e-6)`).
   - During evaluation of `a2_gdn`: on every pair and crossed document, compute exact $D_{a:b} = -\sum_{t=a+1}^{b} \log(\max(\gamma_t, 10^{-12}))$ and $R_{a:b} = \exp(-D_{a:b})$ in float64 for:
     - `init_to_query`: `[c.initial_span[1], seq_len)` (pairs) / `[(doc.init_page + 1) * page_size, seq_len)` (crossed)
     - `directive_to_query`: `[c.directive_end, seq_len)` (pairs) / `[(max(doc.directive_pages) + 1) * page_size, seq_len)` (crossed)
     - `upd1_to_upd2`: `[(min(doc.directive_pages) + 1) * page_size, max(doc.directive_pages) * page_size)` (crossed only)
     - `filler_pre_init`: `[(max(archive_record_pages) + 1) * page_size, init_page * page_size)` (when non-empty)
     - `filler_post_dir`: `[c.directive_end, seq_len)` (pairs) / `[(max(doc.directive_pages) + 1) * page_size, seq_len)` (crossed)
     Aggregate `D` and `R` distributions (`mean, median, q10, q90, min, max`) plus per-panel `gamma` quantiles & `sat_one_frac` into the panel summary under `gdn_decay_telemetry`.
   - When `--gdn-decay-clamps` is enabled and `("a2_gdn", "final")` is evaluated, ALSO evaluate `a2_gdn` with `decay_override="one"` (arm key `a2_gdn_clamp_one`) and `decay_override="init_bias"` (arm key `a2_gdn_clamp_init`) on the exact same panels, sharing the same prefill & decode cache, recording their full panel metrics (and JSONL rows with `arm="a2_gdn_clamp_one"` / `"a2_gdn_clamp_init"`).
8. **16K & 4K Copy-Reader Position-and-Digit Forensics (`--reader-diagnostics`)**:
   - For each evaluated length (`4k`, `16k`), collect unique forced-gold-page requests `(prefix_sha256, entity, gold_page)` across the pair and crossed panels (on the neutral host, using the 4K-only `copy_reader`).
   - Run ONE teacher-forced forward pass per unique request (`prompt = q + ans[:-1]`, `logits_to_keep=4`) + greedy 4-digit decode (reusing cached decode if already computed!).
   - Compute:
     - `digit_probs`: `[p(d1), p(d2), p(d3), p(d4)]` (softmax prob of gold token at each of the 4 digit positions)
     - `digit4_margin_vs_eos`: `logit[gold_d4] - max_eos_logit` (over tokenizer `eos_token_id` and `<|im_end|>` if present)
     - `digit4_margin_vs_punct`: `logit[gold_d4] - max_punct_logit` (over single-token punctuation IDs among `(".", ",", "\n", ":", ";", " ", "!", "?", "-\n", ".\n")` that exist as single tokens in `tok`)
     - `digit4_margin_vs_top_other_digit`: `logit[gold_d4] - max_other_digit_logit` (over the other 9 ASCII digits `'0'..'9'`)
     - `gold_page`, `n_remote`, `query_distance_pages = n_remote - gold_page`, `gold_position` (if available), `forced_gold_exact` (bool), `first_wrong_digit` (`1..4` or `None`).
   - Aggregate into `report["reader_diagnostics"][f"{length // 1024}k"]`: overall forced-gold accuracy, count of errors & breakdown by `first_wrong_digit`, mean `digit_probs`, mean digit-4 margins, quartile-stratified accuracy (`Q1..Q4` by `gold_page`), and for 16K specifically `< 108` vs `>= 108` accuracy & digit-4 margins!
   - Also support optional `--calibrate-length-reader` (default `False`, NEVER enabled in Stage D): trains a separate stateless 4K+16K reader (`30` steps 4K + `30` steps 16K on `train` split only, saved to `length_calibrated_copy_reader.pt`), evaluates forced-gold + `a4_wy` final routed pages under clearly separated key `length_calibrated_copy_gen` (NEVER overwriting `copy_gen`!).
9. **Output Files & Verification**:
   - Write compressed `<out_json_stem>_examples.jsonl.gz` (using `gzip.compress(..., mtime=0)` for deterministic bytes!), record `examples` filename, `examples_sha256` (SHA-256 of **uncompressed** JSONL bytes — matching `Turn13_KVBind_Readback.py`!), `examples_gz_sha256`, `example_count`, `doc_hashes` (per panel sorted list of `prefix_sha256`), `prefix_kv_immutable`, `frozen_files_sha256`, and `wall_sec`.
   - Print clean progress lines (`flush=True`) during cache build, training, and evaluation.

### Module 3: `remapkv/regime2/kvbind_eval_gates.py`
Standalone read-only CLI (`python -m remapkv.regime2.kvbind_eval_gates --stage stageC|stageD --jsons ... [--reference-s81-dir ...] [--out-json ...]`) that:
1. Reads all supplied seed report JSONs and independently decompresses & verifies every sibling `.jsonl.gz` against `examples_sha256`, verifies `frozen_files_sha256` against live disk files, verifies `split` (`dev` for `stageC`, `test` for `stageD`), verifies `checkpoint == "final"` and `checkpoint_sha256`, and recomputes all pair & crossed routing/copy_gen/frozen_gen/balanced/rebind/donor/swap/zero metrics directly from JSONL rows (raising `AssertionError` on any mismatch > `1e-12`!).
2. Checks **0% document overlap** across seeds (by `prefix_sha256`) AND optionally against Stage B+ v4 `s81` ledgers when `--reference-s81-dir` is passed.
3. Computes per-seed metrics, seed-level mean, sample std, min, max, exact 5-seed Student-$t$ 95% CI ($\bar{x} \pm 2.776445 \frac{s_x}{\sqrt{n}}$ for $n=5$, and general $t_{0.975, n-1}$ fallback for $n=3$ or other $n$), paired differences + 95% CIs (`a4_wy - a2_gdn`, `a4_wy - a4_innov`, `a4_wy - a3_residual`, `a4_wy - slot_memory`), and document-level paired discordances (`n_both_pass, n_a4_only, n_other_only, n_both_fail`).
4. Evaluates and emits structured PASS/FAIL dicts for:
   - **Stage C Continuation Gate** (`stageC`, fixed step-1,200 `a4_wy` at 4K & 16K-ZS, Turn-13 §6.3):
     - Mean floors: `route_paired >= 0.95`, `route_unrelated_ctrl >= 0.90`, `route_unrelated_rev >= 0.90`, `route_joint4 >= 0.90`, `crossed_both_targets_quartet >= 0.90`, `crossed_all3_quartet >= 0.85`, `route_genuine_donor_redirect >= 0.90`, `copy_gen_rerouted_rebind_retain >= 0.85`.
     - Every-seed floors: `0.90, 0.85, 0.85, 0.80, 0.80, 0.70, 0.80, 0.75`.
     - Integrity checks: `c0_static` `route_paired == 0.0`, `query_blind` `route_joint4 == 0.0` and `crossed_all3_quartet == 0.0`, `a4_wy` `route_zero == 0.0`, `route_pred_exchange_rate == 1.0`, `prefix_kv_immutable is True`, all `gradients_finite is True`.
   - **Stage D Confirmation Gates** (`stageD`, fixed step-1,200 `a4_wy` at 4K & 16K-ZS, Turn-13 §6.4):
     - **Gate D1**: 5-seed mean & 95% LCB floors (`pair >=0.95 / >0.85`, `unrel_ctrl >=0.90 / >0.80`, `unrel_rev >=0.90 / >0.80`, `J4 >=0.90 / >0.80`, `x_both >=0.90 / >0.80`, `x_all3 >=0.85 / >0.75`, `donor >=0.90 / >0.80`) + Stage C per-seed floors + integrity checks.
     - **Gate D2**: 4K `copy_gen_joint4 >= 0.85`, `copy_gen_crossed_all3_quartet >= 0.80`, `copy_gen_rerouted_rebind_retain >= 0.85`; 16K-ZS `copy_gen_joint4 >= 0.70`, `copy_gen_crossed_all3_quartet >= 0.65`, `copy_gen_rerouted_rebind_retain >= 0.85`.
     - **Gate D3**: Comparative superiority (`mean(a4_wy - best_recurrent) >= 0.05` & paired 95% LCB `> 0`) AND Noninferiority vs `a2_gdn` (`paired 95% LCB(a4_wy - a2_gdn) > -0.03` on `route_joint4` & `crossed_all3_quartet` at both lengths).
5. Prints a clear human-readable Markdown summary table and writes JSON if `--out-json` is passed.

### Module 4: `remapkv/tests/test_kvbind.py`
Comprehensive fast offline CPU pytest suite covering ALL 10 mandatory Turn-13 §6.2 checks:
1. `test_frozen_files_untouched`: verify exact SHA-256 of all 5 frozen files.
2. `test_suffix_causality_all_arms`: verify exact `0.0` max abs diff on `bound_e`, `bound_v`, `M_I`, `M_B`, `M_D`, and `M_F` replay across ALL 8 arms (`PRIMARY_ARMS + DIAGNOSTIC_ARMS`).
3. `test_gdn_gamma_one_matches_wy_forward_and_backward`: verify `a2_gdn` with `decay_override="one"` matches `a4_wy` on forward state, logits, AND gradients w.r.t. writer/query/params (`max_abs_diff < 1e-5`).
4. `test_slot_memory_temperature_symmetry_and_ema_ref`: verify `s_w = s_r = 8.0` init, independent learnable clamping `[1, 64]`, exact chronological EMA equivalence to a sequential token-by-token reference loop, and sharp attention `p_max > 0.9` on matched unit key.
5. `test_a3_residual_aligned_init_and_zero_state`: verify `U_0 == W_addr^T` exact after `copy_shared_init`, `beta == 1.0`, exact `zero_state` world invariance (`p_zero[0] == p_zero[1]`), and finite non-zero gradients to `res_up` & `res_log_beta`.
6. `test_a4_additive_matches_sequential_ref`: verify `a4_additive` matches sequential additive accumulation + chunk-boundary Frobenius projection `16.0` and shares `shared_init_sha256` with `a4_wy`.
7. `test_pilot_to_production_replay`: import `CausalKVBindDualRouter` from `pilot_causal_kvbind_full.py` and verify exact numerical replay (`max_abs_diff <= 1e-5`) against `KVBindRouter` across `(a4_wy, a4_innov, a2_gdn, query_blind, c0_static)` when loaded with identical weights on a dev-only tiny fixture (forward + 1-step gradients).
8. `test_redaction_isolation_and_controls`: verify writer payload redaction (no 4-digit archive codes in `h0`/`h12`), neutral directive isolation, `query_blind` NaN-question invariance, `c0_static` zero state & zero donor redirect, and `state_accounting` totals.
9. `test_fail_closed_guards_and_phase_disjointness`: verify `--split test` rejected in `train` mode and rejected without `--unlock-sealed-test`, corrupted checkpoint SHA rejected in `eval` mode, cache key mismatch rejected, `val_crossed=0` clean execution, and fresh phase RNG namespaces disjoint from legacy `nope/` and across seeds.
10. `test_end_to_end_train_eval_and_gates_roundtrip`: tiny CPU `--mode train` -> frozen checkpoint verification -> `--mode eval --split dev` (with `--gdn-decay-clamps` and `--reader-diagnostics`) -> `kvbind_eval_gates.py` verification of `.jsonl.gz` uncompressed SHA-256, per-checkpoint `balanced_routing`, GDN decay telemetry, reader digit-4 diagnostics, and prefix KV immutability.

## 4. Verification Requirements Before Returning
1. Run `pytest -v remapkv/tests/test_kvbind.py` — ALL tests MUST pass (100% green).
2. Run `pytest -q remapkv/tests/test_gate0_math.py remapkv/tests/test_nope_router.py` — verify zero regressions.
3. Run `git status --short` and `sha256sum` of all 5 frozen files — confirm ONLY the 4 new files exist and all 5 frozen files are bit-for-bit untouched.
4. Report concisely in English: files created, exact test command outputs, any edge cases handled, and exact line counts.
