# Fast Tier-L Independent Read-Only Code Audit — Path A Mechanism Pack (`M1`, `M2`, `M3`)

Please respond strictly in **English**.

Inspect the latest commit on `/home/erzhu419/mine_code/MEIS` (branch `meis-v2-concentric-kv`) relative to Turn-7 closeout `e8c203b39a2c858240bd64c855168c128d295842` in **read-only** mode (`gpt-6.3-astra @ ultra`).

Keep this audit fast and strictly scoped to concrete correctness / anti-cheating / zero-regression checks:
1. **Frozen Assets & Zero Regression**:
   - Confirm `remapkv/phase2_benchmark.py` SHA-256 equals `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`.
   - Confirm zero changes to archived ledgers or frozen MEIS v1 directories.
   - Confirm default behavior (`gdn_deadzone=False`, `clean_context_va_loss=False`) preserves `_protocol`, `load_prior`, `gate2`, legacy `--centered-va-loss`, and `--confirm` rejection of both diagnostic flags.
2. **`M1` (`--gdn-deadzone`, `A2-DZ`)**:
   - Verify exact mathematical formula $\beta_t^{DZ} = \operatorname{clip}((\sigma(\ell_t)-0.4)/0.6, 0, 1)$, consistent application across eager, Triton chunk scan (`_GDN`), single-step decode, AND `_final_evaluation` nuisance write-gate mass, while preserving raw-logit BCE event supervision and GDN state decay at $\beta=0$.
3. **`M2` (`remapkv/scripts/eval_margin_decomposition.py`)**:
   - Verify read-only checkpoint loading (zero mutation), exact alignment with `_data_seeds()["primary"]`, exact full-remote-page margin formulas $m_{\text{stale}} = s_g - s_{\text{stale}}$ and $m_{\text{other}} = s_g - \max_{j \notin \{g, \text{stale}\}} s_j$ (gold labels used ONLY for metric scoring, never model forward!), correct `no_correction` zeroing and `state_interchange` donor/host alignment, and no bugs/NaNs when `A2/A3/A4/A7` checkpoints are replayed.
4. **`M3` (`--clean-context-va-loss`, `CVA-clean`)**:
   - Verify `query_context` captures pre-residual $x_i$ (BEFORE adding $\delta$), evaluates per-example $F_Q(x_i + v_b) - F_Q(x_i)$ without averaging across contexts, preserves gradients through both $F_Q$ calls, and matches the exact candidate set/target alignment.

Return a crisp verdict (`PASS` or `FAIL`, `P0 / P1 / P2` counts) with concrete line-anchored findings only.
