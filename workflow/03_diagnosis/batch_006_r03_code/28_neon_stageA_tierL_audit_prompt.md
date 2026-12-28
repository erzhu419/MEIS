# Independent Read-Only Tier-L Forensic Audit — Turn-11 Stage A (`NoPEPageRouter`)

Please respond strictly in **English**.

You are an **independent, adversarial read-only forensic auditor** auditing three newly implemented files before launching live `Qwen2.5-1.5B-Instruct` GPU experiments (Turn-11 Stage B Canary):
- `remapkv/regime2/nope_router.py`
- `remapkv/regime2/nope_router_runner.py`
- `remapkv/tests/test_nope_router.py`

## Scope & Strict Evidence Discipline
Audit concrete code, mathematics, benchmark invariants, and metric calculations against Turn-11's requirements (`workflow/03_diagnosis/batch_006_r03_code/26_web_turn11_diagnosis.md` & `27_neon_stageA_nope_router_prompt.md`). Classify findings strictly as:
- **P0 (Blocker)**: Mathematical error, information leakage / shortcut, metric bug, unfair baseline bug, frozen-file mutation, or crash on real `Qwen2.5-1.5B-Instruct` (4K / 16K BF16).
- **P1 (Important)**: Missing invariant check, silent edge case, or protocol deviation worth fixing before Stage B/C.
- **P2 (Minor)**: Style/nitpick (do NOT inflate P2 into P0/P1).

## Mandatory Verification Checklist
1. **Frozen File Integrity**: Confirm `git diff HEAD -- remapkv/core.py remapkv/phase2_benchmark.py remapkv/regime2/rope_adapter.py remapkv/regime2/stage0a_benchmark.py remapkv/regime2/stage0a_runner.py` is empty and SHA-256 hashes match.
2. **`P0-01` Exact Token-Decay GDN**: Verify `exact_gdn_chunk_wy` implements $M_t = d_t M_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ (and matching $G_t$) identically to `exact_gdn_sequential_ref` on BOTH forward AND backward gradients — including zero-gate rows, near-zero decays, and chunk-boundary Frobenius projection! Check if `a2_gdn` has any unfair handicap vs `a4_wy`/`a4_innov` (shared init, grad flow, param count, decay clamping).
3. **`P0-02` Corrected `donor_redirect`, `pred_exchange`, & Per-Example Archiving**: Verify `route_genuine_donor_redirect` and `gen_genuine_donor_redirect` strictly require `swapped != natural` AND `swapped == other_target`, verify `pred_exchange_rate == 1.0` assertion cannot pass vacuously, and verify `c0_static` / `zero_state` cannot get nonzero genuine redirects.
4. **`P0-03` Joint-4, 4-Cut Diagnostics ($M_I, M_B, M_D, M_F$), R1 Exchangeable, & R2 Crossed 3-Entity**:
   - Check `build_state_with_cuts` splits chunks cleanly at exact token cut positions with ZERO post-cut leakage (`M_I`, `M_B`, `M_D`, `M_F`).
   - Check **R1 (`make_exchangeable_pair`)**: verify 0 overlap between `train`/`dev`/`test` projects, vaults, containers, verbs, and init-binding templates; verify BOTH projects use identical phrasing and randomized order; verify NO answer 4-digit codes enter redacted writer inputs and neutral decoder hosts are bitwise identical across worlds!
   - Check **R2 (`make_crossed_quartet`)**: verify 3 distinct projects, 9 distinct archive records, 2 independently updated projects across 4 worlds `(0,0),(1,0),(0,1),(1,1)`, 1 unchanged project, BOTH directive pages excluded from neutral decoder host, redacted writer has zero 4-digit codes and bitwise-identical prefix/post-directive hidden states, and `query_blind` truly ignores `q_h12`!
5. **Conditional Fresh Rebinding ($R_{\text{retain}}$), Sparsity Accounting, & Live Qwen2.5-1.5B Compatibility**:
   - Verify BOTH fixed-page and rerouted conditional rebinding retention compute $\sum T^{\text{orig}} T^{\text{fresh}} / \sum T^{\text{orig}}$ (never marginal ratio!).
   - Verify `lambda_sparse` is applied ONCE per world (not twice!), epoch sampling is without replacement, shared master init (`copy_shared_init` / `shared_init_sha256`) actually produces identical shared weights across all 7 arms, and `hash_prefix_kv` checks prefix KV immutability before/after evaluation.
   - Check for ANY BF16 / CUDA / Qwen2.5-1.5B shape/dtype/OOM hazard in `nope_router_runner.py` (especially `a3_residual`, `slot_memory`, `crossed_quartet` 16K/4K page counts, `train_shared_copy_reader`, and `--check-prompt-oracle`).
6. **Run `pytest -q remapkv/tests/test_nope_router.py`** read-only to confirm passing tests.

End your report with a crisp summary table: `Verdict: PASS / FAIL`, `P0: <N>`, `P1: <N>`, `P2: <N>`.
