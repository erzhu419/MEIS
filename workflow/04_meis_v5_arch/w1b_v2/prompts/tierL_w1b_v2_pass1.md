# Tier-L Pass 1 Read-Only Audit — MEIS v5 Week-1b-v2 Micro-Repair

You are an independent **read-only** forensic auditor (`gpt-6.3-astra @ ultra`). Do NOT modify any files and do NOT launch GPU jobs or pytest sweeps. Respond in **English** with a clear verdict (`VERDICT: PASS_P0_ZERO` or `VERDICT: P0_FOUND`) and a concise table of findings (`P0/P1/P2`, file:line, concrete trigger/impact, minimal fix).

## Scientific P0 Threat-Model Boundary
ONLY bugs, crashes, silent NaNs/wrong denominators, cheating/spoilers, train/eval leakage, or inactive claimed mechanisms reachable via **real production code paths / real datasets** qualify as blocking `P0`. Synthetic disk-tamper / private-key forgery probes and minor style preferences are max `P2`.

## Files to Audit (Diff vs `34558f8`)
1. `meis_v5/config.py`
2. `meis_v5/arms.py`
3. `meis_v5/eval_regime_s.py`
4. `meis_v5/train_week1b_v2.py` (new)
5. `tests/v5/test_week1b_v2.py` (new)

Reference contract: `workflow/04_meis_v5_arch/w1b_v2/00_triage_decision.md`.

## Checklist
1. **Normalized additive kernel page directory**: exact Turn-3 formula ($e_i = \mathrm{normalize}(W_k \phi(a_i))$, $s_j = \sum_{i\in P_j} e_i / \sqrt{|P_j|}$, $u = \mathrm{normalize}(W_q^{\mathrm{page}} q_c)$, $\ell_j = \tau u^\top s_j$, $\tau$ init `16` clamped `[1,64]`, NO extra $1/\sqrt{d}$), `q_bucket` square `[d, d]` (zero dead padding columns), strict `O(Nd/B)` public-only summaries (no payload/validity leak), shared differentiable `_score_pages` between inference and training `stages["bucket"]`, FP32 scoring under BF16 autocast.
2. **1-layer intra-header self-attention**: Pre-LN TransformerEncoderLayer (`d=128, 4H, FFN=256, SiLU, dropout=0`), retains `hdr_pos` and `hdr_norm`, strict `src_key_padding_mask` preventing pad leakage, shared identically across `c4_rtr` and `direct_ptr`.
3. **Genuine-binding gate**: skips bogus Pass-1 `binding()` injection on `F2`/`F3` (`role=="terminal"`) in BOTH train and eval, preserves F3 relational header inspection, does NOT accidentally empty `ranked` (`if two_pass and genuine_bindings and binding_idx is None:`), activates normally on `F1` (`role=="binding"`).
4. **Frozen invariants**: `_binding_vectors` untouched, legacy defaults (`page_directory_mode="legacy"`, `header_encoder_mode="conv"`, `gate_genuine_bindings=False`) keep `to_dict()` & old checkpoints compatible, loss weights/data mix/base-240/`teacher_route=True`/`k=1`/learned-`NULL` untouched, zero diff on frozen MEIS v1–v4 and Week-1a/1b archive files.
5. **`force_gold_page_only`, `_revision` additive diagnostics, `train_week1b_v2.py`**: check `force_gold_page_only` preserves natural binding/8-way ranking/`NULL`, check `_revision` denominators/paired aliasing/false-`NULL` counts (real-runtime bugs!), check `train_week1b_v2.py` resume RNG preservation, `dir_grad_norm`/`bucket_tau` logging, `full_causal` `--lr-total-updates 1024`, and `arm_gpu_s_forecast` formula (`spent + 1.10 * ((U-step)*t_75 + panels*E_last)`).
