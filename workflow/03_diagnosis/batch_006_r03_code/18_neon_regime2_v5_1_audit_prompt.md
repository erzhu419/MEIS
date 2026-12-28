# Independent Read-Only Tier-L Code & Protocol Audit — Regime 2 Stage 0A v5.1 (Turn-8 Option A Screening Canary)

Please respond strictly in **English**.

## Scope & Context
You are performing a fast, rigorous, **read-only** forensic audit of Stage 0A v5.1 (`git diff 8c433e1..852b7a8` on branch `meis-v2-concentric-kv` in `/home/erzhu419/mine_code/MEIS`) **before** we launch the Turn-8 §6.1 authorized 4-arm 4K screening canary (`C0=attuner_qlora`, `C1=remapkv`, `C2=remapkv_hybrid`, `C3=remapkv_hybrid_attn`; 250 steps, `B=4`, `lr=1e-3`, `lambda_kl=0.0`, `lambda_route=0.5`, `preserve_weight=0.25`, `eval_pairs=64` balanced dev pairs, `seed=77`, `seq_len=4096`).

Modified files in `8c433e1..852b7a8`:
- `remapkv/regime2/rope_adapter.py`
- `remapkv/regime2/stage0a_benchmark.py`
- `remapkv/regime2/stage0a_runner.py`
- `remapkv/tests/test_regime2_stage0.py`

## Mandatory Audit Checklist
Inspect the exact code diff and relevant functions line-by-line (you may also run read-only `git diff` / `python3` inspection commands; do NOT modify any files):

1. **Frozen File Integrity**:
   - Confirm `remapkv/phase2_benchmark.py` (SHA-256 `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`), `remapkv/core.py` (SHA-256 `11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76`), and all v1 directories were untouched.

2. **Hybrid Readouts (`C2 = remapkv_hybrid`, `C3 = remapkv_hybrid_attn`) & Unified Residual Input**:
   - Verify `C2` and `C3` implement `u = in_proj(z)` + `dyn_scale * sigmoid(gate(z)) * from_state(norm(to_state(u)) @ M^T)` projected through `out_proj(...)`, so setting `state_override="zero"` (`M=0`) zeroes ONLY the dynamic state branch while keeping the trained static `out_proj(u)` pathway completely intact.
   - Verify Step-0 exact equivalence (`0.0` diff) holds across all 6 trainable arms (`attuner_qlora`, `residual_recurrent`, `gdn_residual`, `remapkv`, `remapkv_hybrid`, `remapkv_hybrid_attn`).
   - Verify `C3` learned intra-block attention pooling (`softmax(a^T RMSNorm(h_i))`) handles padding/block shapes cleanly, passes gradients properly, matches `adapter_resource_profile()` FLOP accounting, and sets `request_parity_by_arm["remapkv_hybrid_attn"] = False` so an over-budget pilot cannot pass silently while still allowing the authorized 4K screening run (`--smoke`).
   - Verify `residual_recurrent` and `gdn_residual` consume unified frozen `input_layernorm(x)` input without altering the residual skip connection semantics.

3. **Late-Layer Eligible-Remote-Only Top-K Hinge Routing Loss & 75/25 Preservation Mixture**:
   - Verify `training_loss()` defaults to the final 8 adapted layers, strictly excludes page 0 (sink) and local-window pages (`>= n_remote`), computes the competing $K$-th largest score $S^{(-b^*)}_{(K)}$ exclusively over eligible remote competitors (never including `gold_page` or ineligible pages), and produces zero routing gradient to early layers/sink/local pages.
   - Verify `_backward_world()` and `_train()` implement the 75/25 revision/preservation mixture cleanly without mutating frozen prefix KV, without gradient-scale bias across `batch_size`, and with randomized pair presentation order independent of design-cell index.

4. **Multi-Page `oracle_pages` & Four Oracles (`copy`, `assisted`, `composition`, `unrelated_composition`)**:
   - Verify gathered `sparse_attention()` handles multi-page `oracle_pages` with NO duplicate-page double-counting (e.g., if an oracle page overlaps with page 0 or repeats), and verify `composition` oracle exposes the exact same visible remote page set `{directive_page, *candidate_pages}` in both control and revision worlds.
   - Verify `unrelated_composition` oracle exposes `{init_page, *unrelated_candidate_pages}` cleanly and does not leak the target world's answer.

5. **State-Dependence & Geometry Diagnostics (`_evaluate`, `_paired_swap`, `_state_geometry`, `_writer_admissions`)**:
   - Verify `mean_state`, `cross_donor`, `zero`, and `shuffled` interventions are computed accurately on the exact same checkpoint and pairs.
   - Verify `paired_swap_pred_flip_rate`, `paired_swap_donor_redirect_rate`, `paired_swap_pairs_lost`, `paired_swap_pairs_gained`, `paired_swap_topk_change_rate`, `paired_swap_first_logit_diff_frob`, and `projected_delta_q_diff_frob` / `projected_delta_q_post_add_diff_frob` (holding normalized host input `z` fixed!) have no off-by-one bugs, no stale-cache bugs, and no silent miscalculations.
   - Verify `delta_M_after_directive_frob`, `delta_M_at_query_frob`, `delta_M_retention_ratio`, `within_pair_delta_M_frob`, `cross_history_delta_M_frob`, and `_writer_admissions` (`archive`, `directive`, `filler`, `confirmed`, `rejected`) compute block indices and spans accurately (especially checking whether `directive_end - 1 // BLOCK` vs half-open `[start, end)` spans have any boundary bug!).
   - Verify the `--smoke` command we plan to run (`--smoke --model-path /home/erzhu419/models/Qwen2.5-1.5B-Instruct --arm <arm> --seed 77 --seq-len 4096 --steps 250 --batch-size 4 --eval-pairs 64 --lr 1e-3 --lambda-kl 0.0 --lambda-route 0.5 --preserve-weight 0.25 --dtype bf16`) actually runs ALL required Turn-8 §6.1 / §3.2 metrics on the balanced 64-pair `dev` split without skipping anything needed for the §6.3 screening kill-switches.

6. **Stage 0A v5.1 Benchmark (`F3a` Unique-Vault Pointer Indirection)**:
   - Verify split-disjointness of vault names and entity pools, balanced 32/64-pair factorial blocks (`16/16`, `32/32`), remote directive placement (`>= 1024` tokens before query at 4K, `>= 4032` at 16K), `init_page` strictly after archive and before `directive_page`, and correctness of `swap_archive_payloads()` and `strip_evidence_payloads()`.
   - **Known & Pre-Accepted Screening Limitations (do NOT flag as P0 unless a NEW bug exists)**: The mandated `F3a` single-sentence wording has a known comma-position difference (`sa=1` vs `sa=0`) and cross-world frequency + first-mention tie-break (`75%`), which are explicitly tested and pre-accepted ONLY for this 4K 250-step Option A engineering screen (and must be revisited before any 24-shard pilot claim). Focus on detecting any *new* leakage, broken span, bug, or metric error!

## Required Output Format
1. **Verdict for Launching 4K Option A Screening Canary**: `PASS` or `FAIL` (`P0 = <N>`, `P1 = <M>`, `P2 = <K>`).
2. **Itemized Findings** (file path, line numbers, concrete reproduction/evidence, exact impact, and minimal fix if `P0`/`P1`).
3. **Checklist Table** covering items 1–6 above with concise evidence.
