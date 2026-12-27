# Fast Tier-L Independent Read-Only Code Audit — Regime 2 Stage 0A (`remapkv/regime2/`)

Please respond strictly in **English**.

Perform an independent **read-only** forensic audit (`gpt-6.3-astra @ ultra`) of the newly created `remapkv/regime2/` package and `remapkv/tests/test_regime2_stage0.py` on `/home/erzhu419/mine_code/MEIS` (branch `meis-v2-concentric-kv`) against the Turn-7 blueprint (`workflow/03_diagnosis/batch_005_turn6_confirm_5seed/07_web_turn7_diagnosis.md`, §3–§4.1).

Verify concretely:
1. **Frozen Assets & Zero Touch to Phase I/II**:
   - Confirm ZERO modifications to existing `remapkv/` files, frozen `phase2_benchmark.py` (SHA-256 `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`), archived ledgers, or frozen MEIS v1 directories.
2. **Pre-Norm Pre-RoPE Injection & Prefix KV Immutability (`rope_adapter.py`)**:
   - Verify $\tilde{q}_{\ell,t} = R_t N_Q(q^0_{\ell,t} + \gamma_{\ell,t} P_\ell M_{t^-} \hat{q}_{\ell,t})$ is genuinely injected pre-norm and pre-RoPE on adapted layers `(12, 16, 20, 24)` while cached keys remain untouched.
   - Verify prefix KV SHA-256 immutability checks actual `[0:prefix_len]` keys/values across ALL layers before and after adaptation (not a stub).
   - Verify causal writer (`32×32` FP32 state `(M, G)`) reads ONLY frozen layer-12 pre-question prefix hidden states in fixed 32-token blocks (zero answer labels, evidence IDs, future question tokens, or oracle update indicators!).
   - Verify **zero-adapter equivalence** at Step 0 AND genuine **shared residual stream injection BEFORE `input_layernorm`** on `residual_recurrent` and `gdn_residual` (so downstream attention Q/K/V AND MLP consume the perturbed residual stream rather than collapsing into $W_Q$!).
   - Verify `attuner_qlora`, `residual_recurrent`, `gdn_residual`, and `remapkv` are genuinely matched within `±8%` on trainable params & FLOPs, share the identical sparse routing budget (`page=64, topK=4, local=512`), and receive uniform routing loss $\mathcal{L}_{\text{route}}$ on differentiable pre-selection page scores $S_{g,b}$.
3. **Anti-Cheating & Leakage Audit on Stage 0A Benchmark (`stage0a_benchmark.py` & `stage0a_runner.py`)**:
   - Verify strict disjointness of train / dev / test entities, templates, and synthetic payloads.
   - Verify **ZERO payload string/token leakage** in revision update clauses.
   - Verify `oracle_pages` is NEVER passed during normal training or competitive evaluation (strictly restricted to oracle-evidence competence check).
   - Verify no zero-KL trap at initialization (`answer CE` + `route CE` + `KL` gradients flow cleanly through adapter params while backbone params stay frozen) and that `evaluate_stage0a_gate()` implements Turn-7 §4.1 faithfully without weakening any kill-switch.

Return a crisp verdict (`PASS` or `FAIL`, exact `P0 / P1 / P2` counts) with line-anchored findings.
