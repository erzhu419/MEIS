# Neon Surgical Fix Prompt — Track 3A Cycle 1 (Resolve Tier-L P0-1, P1-1, P1-2 + Hardened Continuous Gate-3)

You are fixing **MEIS v4 Track 3A** inside `/home/erzhu419/mine_code/MEIS/.meis_v4_wt_t3a` (branch `v4/track3a-pde-m1`).
Respond strictly in **English**.

## Hard File Whitelist
- **ONLY edit these 3 files**:
  1. `hegelkv/v4/track3a_pde_multishell.py`
  2. `hegelkv/v4/run_track3a.py`
  3. `hegelkv/tests/test_v4_track3a.py`
- NEVER modify any other file.

## Required Fixes (ALL 5 Mandatory)

### 1. Fix P0-1 — Symmetric `query_scope` Access Across ALL Arms (CRITICAL!)
Previously, `query_scope = codes[tokens[:, -9]]` was ONLY consumed inside `if ring is not None`, structurally preventing `a4_single_shell`, `cms_periodic_clock`, and `pde_4shell_no_aufhebung` from distinguishing paired `regime_return_aufhebung` vs `stay_in_b` episodes (mathematical 50% ceiling!).
- **Fix**: Give **EVERY** arm (`a4_single_shell`, `cms_periodic_clock`, `pde_4shell_no_aufhebung`, `pde_4shell_aufhebung`, `pde_8shell_aufhebung`, `pde_4shell_nosalience`) an identical shared scope-conditioned query encoder:
  ```python
  self.scope_query = nn.Linear(d, d, bias=False)
  q_hat = F.normalize(codes[tokens[:, -7::2]] + self.scope_query(query_scope)[:, None], dim=-1)
  ```
  *(Pass `query_scope` into `read()` and/or `q_hat` identically for ALL arms, including `cms_periodic_clock`! Keep `AufhebungRing` as the ONLY extra memory mechanism — never give ring arms exclusive input access!)*
- Also remove the hardcoded `self.mix.bias[-1] = math.log(3 * (shells - 1))` majority-vote initialization so all shells start fairly (zero-initialized bias)!
- **Mandatory regression test**: Generate matched `regime_return_aufhebung` vs `stay_in_b` pairs (differing only at token `-9`) and assert that **ALL 6 arms** produce strictly nonzero logit difference (`> 1e-4`) between returning to A and staying in B (with zero NaN)!

### 2. Fix P1-2 — Frobenius-Project Departing Archive Snapshots
In `_event_scan()`, `departing = state[:, -1] + (error[:, -1] * before) @ keys.mT` bypassed `frobenius_project(..., self.cfg.b_max)` before calling `ring.archive(...)`!
- **Fix**: Whenever `self.cfg.b_max is not None`, apply `departing = frobenius_project(departing, self.cfg.b_max)` before archiving into `AufhebungRing` (keeping inactive rows bitwise unchanged!).
- **Mandatory regression test**: Test `b_max in (0.0, 0.1, 0.5)` on a prefix-before-conflict chunk and verify the restored archived core norm is strictly `<= b_max + 1e-5` (and `== 0.0` for `b_max == 0.0`)!

### 3. Fix 3A-1 — True Over-Capacity Associative Churn (`KEY` vocab & churn count)
Previously `ids[8:24]` had only 16 distinct churn entities in `d_state=32` (`4 + 4 + 16 = 24 < 32`), so a single `32×32` matrix could hold every key nearly orthogonally!
- **Fix**: Expand the `KEY` vocabulary cleanly (e.g., `KEY=24, VALUE=216, CUE=232, VOCAB_SIZE=248` — keeping `N_CLASSES=16`!) so each episode draws from `>= 64` distinct local churn entities (`entities = ids[8:8 + max(16, min(96, count))]` when `seq_len >= 4096`), emitting `50` churn updates at `4K`, `200` at `16K`, and `400` at `32K` so `a4_single_shell` genuinely encounters associative interference!

### 4. Fix 3A-2 & 3A-3 — Continuous Neural Evidence & Continuous *Aufhebung* Trigger (NO Discrete Integer-Equality Shortcut!)
Previously `binding_evidence(keys, values)` checked exact integer token equality `k[t] == k[t-1]` and `v[t] == v[t-1]`!
- **Fix**: Replace discrete integer-equality `binding_evidence` inside `ContinuousRadialPDEMemory._event_scan()` with **continuous neural evidence/conflict** computed purely from continuous `(k, v)` unit vectors (causal, zero peeking at raw integer token IDs!):
  - Running continuous key-support familiarity `f_sup` via `diagonal_support(gram, keys)` (or continuous cosine-kernel running count `n_cont` accumulated causally over prior chunk keys `sum_i alpha_prior * relu(k_t^T k_i)^p` inside the continuous vector space, with `n_cont` initialized to `0`!),
  - Continuous prediction agreement `align = (prediction * v.mT[:, None]).sum(-1)` and guarded directional innovation `delta = guarded_directional_innovation(prediction, v.mT[:, None])`!
  - Continuous **evidence-gated consolidation** across shells: a shell `s > 0` opens when `gate > 0` and continuous support `f_sup` (from outer shell's Gram support) indicates a repeated/supported binding (using learnable continuous threshold, NO discrete integer equality mask!).
  - Continuous **conflict-driven *Aufhebung* trigger**: replace the discrete `conflict[:, part]` mask in `_event_scan()` with continuous core conflict: `overwrite = (alpha[:, -1] > 0) & (f_sup_core > tau_fam) & (delta_core > tau_flip)` (computed from continuous `gram[:, -1]` and `state[:, -1]` predictions against `v`!).
  - **CRITICAL**: Keep exact **bitwise zero-gate clock invariance** (`torch.where(active_mask, updated, M_prev)` and zero-gate skip when `alpha == 0`)!
  - Keep `no_salience=True` strictly blocking any raw surface embedding (`self.embedding(verb/scope)`) from entering the gate logits!

### 5. Fix P1-1 — Break Trivial Exact Streaming Shortcut in `R2_Gate3_Stress` + Matched-Write Filler Control
- Allow local churn entities to occasionally repeat the same value (`p=0.25` repeat instead of banning consecutive repeats!),
- Include occasional partial key-confirmation repeats among local distractors in `no_salience_conflict` (e.g., some distractors appear twice with the same value while global rules appear 3–4 times with randomized count and 1 noise contradiction), so "any two adjacent equal tokens" is no longer a 100% cheat!
- Add a clean **matched-write filler-only** diagnostic evaluation (`filler_only_4k` vs `filler_only_32k` — same exact 50 churn events, only changing boilerplate filler length!) in `run_track3a.py` so `filler_drift_matched_writes` measures pure token-clock filler invariance cleanly!

## Verification Before Finishing
1. Run `pytest -q hegelkv/tests/test_v4_track3a.py` — ALL tests must pass (including new symmetric-cue test, small-radius archive test, continuous no-token-equality evidence test, and zero-gate bitwise invariance!).
2. Run a quick 100-step CPU smoke comparing `a4_single_shell`, `pde_4shell_no_aufhebung`, and `pde_4shell_aufhebung` (`--train-len 1024 --eval-lens 1024 --eval-episodes 32`) verifying baselines can distinguish paired Return-A vs Stay-B and the task is non-trivial!
3. Confirm `git status --short` shows ONLY the 3 whitelisted files, commit cleanly on `v4/track3a-pde-m1` with message `v4(track3a): fix P0 symmetric scope cue, harden Gate-3 churn, and use continuous neural evidence`.
