# MEIS v5 Week-1b-v2 — Turn-3 Triage Decision & Execution Contract

- **Source Review**: `workflow/04_meis_v5_arch/w1b_pilot/03_web_turn3_reply.md` (`meis-v5-hegel-attn-gpt`, `6.3 Astra Pro` max, `0` downgrade, `347.8s`, verified on `34558f87fa3b6af5cce5cbb98c7a80e403519b0a`)
- **Verdict**: **`APPROVE_WEEK1B_V2_MICRO_REPAIR — RETAIN_C4 — HOLD_12_SLOT_RERUN — REGIME_M_HOLD — PAPER_OFF`**
- **Budget Cap**: **`<= 1.0000 GPU-h` (`3,600 GPU-s`)** cumulative across all 3 arms, charged 96u canary, dev evaluations, and post-run diagnostics on `jtl110gpu` (`node007` excluded, `jtl110gpu2` untouched).
- **Zero-Diff Frozen Boundaries**: `remapkv/`, `hegelkv/`, `paper*/`, `phase*/`, `workflow/04_meis_v5_arch/w1_regime_s/`, `workflow/04_meis_v5_arch/w1b_pilot/results/`, and `Assumption-Agent`.

## 1. Accepted Turn-3 Amendments & Forensic Corrections

1. **Normalized Additive Kernel Page Directory (`arms.py`, ACCEPTED — replaces `q1(_pool_ids)`):**
   - For public address features $\phi(a_i)$ (raw `embedding(record.header_token_ids[-1])`), page $P_j$, and conditional query $q_c$:
     - $e_i = \mathrm{normalize}(W_k \phi(a_i))$ (`float32`),
     - $s_j = \frac{1}{\sqrt{|P_j|}} \sum_{i \in P_j} e_i$,
     - $u = \mathrm{normalize}(W_q^{\mathrm{page}} q_c)$ (`float32`),
     - $\ell_j = \tau \cdot u^\top s_j$, $\tau = \exp(\log\tau)$ initialized at `16.0`, learnable clamped to `[1.0, 64.0]`. Do **NOT** divide by $\sqrt{128}$ after normalization.
   - Use one shared differentiable scoring helper for both forward inference and training-time `stages["bucket"]` recomputation (preserving exact `p_j - 1[j=j*]` gradients and teacher-routed answer loss).
   - Keep `summaries` buildable solely from public `header_token_ids[-1]` (zero payload, zero validity leak), and preserve `O(Nd/B)` directory representation cost.
   - **Diagnostics to log**: page margins, tie frequency, `q_bucket`/`page_key`/`log_tau` gradient norms (or eval-time margin/tie stats + balanced random re-partition probe in post-run forensic script).
2. **1-Layer Shared Intra-Header Self-Attention (`arms.py`, ACCEPTED — replaces `nn.Conv1d(d, d, 3, padding=1)`):**
   - One shared Pre-LN TransformerEncoderLayer (`d=128`, `nhead=4`, `dim_feedforward=256`, `activation=F.silu`, `dropout=0.0`, `batch_first=True`, `norm_first=True`, `bias=False`), retaining `hdr_pos` embeddings, strict padding mask (`src_key_padding_mask`), followed by masked mean pooling + `self.hdr_norm` (`LayerNorm`).
   - Identical across `c4_rtr` and `direct_ptr`.
3. **Genuine-Binding Gate in Pass 1 (`arms.py`, ACCEPTED — hygiene only):**
   - In both training and inference, skip Pass-1 `binding()` vector injection when no genuine `role == "binding"` records exist in the opened Pass-1 binding set (`F2`/`F3`). Preserve F3 relational header inspection and log actual opened header counts.
   - **Forensic Correction Recorded**: In Week-1b, `c4_rtr f2_M4_no_binding` kept identical EM (`0.672`), page accuracy (`0.680`), and `p_gold` (`0.5112`), while `answer_nll` shifted slightly (`3.276274 -> 3.312423`), so outputs were nearly identical rather than bitwise identical.
4. **FREEZE `_binding_vectors` for Week-1b-v2 (ACCEPTED):**
   - Depth-1 F1 has no continuation link (`v_d1 = h_root`), yet `t|bkt = 20/64 (31.3%)`, so chain summation cannot explain the d1 gap. Leave `_binding_vectors` untouched for clean attribution.
   - Evaluate `force_gold_page_only` (plus final-link, normalized path mean, and exact public destination lookup variants) as a read-only post-run diagnostic on **every** dev family (`d1`, `d2`, `isolated`).
5. **Broaden F3 Learned Error Decomposition (ACCEPTED):**
   - Outside aliasing (`128`/`124`), survival (`11`/`2`), and restoration (`0`/`0`), `98` (`c4_rtr`) and `128` (`direct_ptr`) learned F3 errors remain, capping joint accuracy at `94.53%` / `92.97%` even if aliasing were perfected. Log full per-case, per-step error tables, paired aliasing success, and false-`NULL` veto vs validity accuracy (including a read-only sole-host-authorized diagnostic, while keeping learned `NULL` for primary scoring).
6. **Dense Baseline `full_causal` 1,024u Sensitivity & Multi-Value Contract (ACCEPTED):**
   - Run fresh `full_causal` with `--updates 1024 --lr-total-updates 1024 --eval-every 64,512,1024` **conditional on cumulative budget cap `<= 1.0000 GPU-h`** (keep archived Week-1b `512u` as the compute-matched baseline).
   - Keep `teacher_route=True, k=1` primary; **do NOT add mixed-`k` training in v2**. Keep `force_k16` / `payload_budget_2` disclosed as OOD negative controls (noting permutation symmetry `Attn(q, ΠK, ΠV) = Attn(q, K, V)` on M7 without per-record routing priors).

## 2. Locked Execution & Repricing Contract

- **Arms / Seed / Dev Split**: `seed=501`, `dev_seed=202702`, `dev_families=128`, `split="dev"`, separate output/checkpoint directories (`results_w1b_v2/`, `ckpts_w1b_v2/`):
  - `c4_rtr`: `updates=512`, `lr_total_updates=512`, `eval_steps=[64, 512]`
  - `direct_ptr`: `updates=512`, `lr_total_updates=512`, `eval_steps=[64, 512]`
  - `full_causal`: `updates=1024`, `lr_total_updates=1024`, `eval_steps=[64, 512, 1024]` (`conditional_on_budget=true`)
- **Repricing Rule (in GPU-seconds, charged 96u canary first)**:
  $$S_{\mathrm{spent}} + 1.10 \sum_i \left[(U_i - 96)\,t_{75,i} + r_i\,E_{64,i}\right] + 240 \le 3600$$
  where $r_i$ is the number of remaining scheduled evals (`1` for `c4_rtr`/`direct_ptr`, `2` for `full_causal`). If forecast exceeds `3600 s`, prioritize `c4_rtr` and `direct_ptr` and defer `full_causal` `1024u`.
- **Prospective Graduation Gates**: `P1–P7` (with dense sensitivity `M1 >= 80% @ 1024u` recorded separately from `P1@512=FAIL`) + **`V2-A`** (`c4_rtr` page hit `>= 90%` on `d1, d2, isolated, M4`), **`V2-B`** (`force_gold_page_only` `>= 60%` on `d1` and `d2`), **`V2-C`** (`c4_rtr` natural `M4 >= 90%`, within `5 pp` of `direct_ptr`), **`V2-D`** (both readers learned paired alias `>= 80%`, typed alias-s1 false `NULL <= 5%`), **`V2-E`** (both readers learned 21-event joint `>= 25%` with full error decomposition).
- **Backward Compatibility Flag**: Expose `ModelConfig` switches (defaulting to the new v2 architecture OR explicit `--v2-arch` / `ModelConfig` defaults verified cleanly against existing tests — see harness contract so legacy checkpoints / tests stay green!).

## 3. Tier-L Pass 1 Audit Disposition (`PASS_P0_ZERO`)

- **Report**: `workflow/04_meis_v5_arch/w1b_v2/reports/tierL_w1b_v2_pass1.md` (`read-only` Codex `gpt-6.3-astra @ ultra`, `2m 27s`, **`VERDICT: PASS_P0_ZERO`**, `0` P0, `1` P1, `1` P2).
- **Pytest (`jtl311linux`, `t246363`, `-W error -p no:anyio tests/v5/`)**: **`97 passed in 52.14s`** (`87` existing + `10` new `test_week1b_v2.py`, zero warnings/failures).
- **Build Fix Applied Pre-Audit**: Replaced harness typo `q_bucket = nn.Linear(cfg.d_model, d)` + `F.pad` with clean square `nn.Linear(d, d, bias=False)` (`meis_v5/arms.py`, `tests/v5/test_week1b_v2.py`).
- **Disposition**:
  - **P1 (`train_week1b_v2.py`, canary `.opt.pt` save-write time)**: Accepted as **accounting note** (do not burn a code-change cycle for ~0.5–1s save duration). Final cumulative `<= 3,600 GPU-s` compliance will be cross-checked directly against **`scheduleurm` wall-clock `finished_at - started_at`** across every canary, resume, and forensic task.
  - **P2 (`eval_regime_s.py`, `s1_selected_null_count` on `full_causal`)**: Accepted as **cosmetic log note** (`s1_false_null_count` / `s1_false_null_rate` already correctly use decoded abstention for `no_reader` arms).
  - **Static complexity note**: `_resolve` builds `page_summaries` per invocation in this prototype; representation cost is `O(Nd/B)` and Regime M serving must cache summaries during causal ingestion.
