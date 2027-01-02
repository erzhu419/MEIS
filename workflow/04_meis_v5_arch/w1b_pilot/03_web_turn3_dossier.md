# MEIS v5 Turn-3 Dossier — Week-1b Repair Pilot Breakthrough & Targeted Root-Cause Diagnosis

- **Repo / Branch / Commit**: `https://github.com/erzhu419/MEIS` · `meis-v5-hegel-attention` · code `f719ec3` (docs/probe pushed with this dossier; see prompt for pushed SHA)
- **Canonical Thread**: REUSE `meis-v5-hegel-attn-gpt` (`6.3 Astra Pro` max) — concise delta update after Turn 2 (`03_web_turn2_reply.md`).
- **Attachments**: `02_w1b_scoreboard.md`, `05_plan_fidelity_and_integrity_audit.md` (raw probe JSON on disk: `workflow/04_meis_v5_arch/w1b_pilot/04_w1b_routing_forensics.json`).
- **Response Language**: Please respond in **English**.

## 1. Executive Summary

Week-1b executed **exactly as authorized** in Turn 2 (`3` arms × `512u`, `seed=501`, `96u` charged canary first, Tier-L Pass 1 `PASS_P0_ZERO`, `87/87` pytest on `jtl311linux`), completing in **`0.7049 GPU-h` total** (`4.26×` under the `3.0000 GPU-h` cap; peak `5.45 GiB` VRAM; `0` failures; `100%` valid `GPU-` NVML telemetry; `0` diff on frozen/Week-1a paths).

**Every single copy-collapse defect from Week-1a is completely cured:**
- **`oracle_route = 100.0%`** for both `c4_rtr` and `direct_ptr` (up from `0.0%` in Week-1a!).
- **`G0 PASS` (`rejected_payload_max_abs_diff = 0.0`)** and **`G1 PASS` (`max_abs_diff = 0.0`)** across all `12/12` dev evals.
- **`c4_rtr` passes `P1`, `P2`, `P5`, `P6`, `P7`** (`F2 M1=M2=99.2%`, `F2_ctrl M1=M4=M5=99.2% / M6=100.0% / M7=97.7%`, `F3 typed bal=98.8% [joint=68.0%, cls=0, stale=0, col=0]`, `F3 learned bal=90.2% [surv=95.7%, rest=100.0%]`).
- **`c4_rtr` proves adaptive two-pass resolution beats the `12.11%` simultaneous-access ceiling**: `f1_isolated = 56.2%` (peak `62.5%` @ `u256`) vs `nb_iso = 11.7%` (**`+44.5 pp` causal drop**), vs `direct_ptr = 12.5%` (`0.0 pp`).
- **`direct_ptr` passes `P1`, `P2`, `P5`, `P6`, `P7`** (`F2_e2e M1–M6 = 100.0%, M7 = 98.4%`, `F3 typed bal = 99.6% [joint=88.3%]`, `F3 learned bal = 89.0%`).

**Only two sharp architectural bottlenecks + one baseline-horizon issue remain** — all three isolated quantitatively by our read-only forensic probe (`t246362`, `04_w1b_routing_forensics.json`, `128` dev families).

## 2. Headline `dev@512` & Forensic Decomposition

| Metric (`dev@512`, `128f`, `dev_seed=202702`) | `c4_rtr` | `direct_ptr` | `full_causal` |
| --- | ---: | ---: | ---: |
| `H_spent` (GPU-h) / Peak VRAM | `0.3393` / `5.38 GiB` | `0.2690` / `5.45 GiB` | `0.0966` / `4.89 GiB` |
| `FW_ppl` / `ans_loss` | `964.7` / `0.0458` | `975.9` / `0.0691` | `991.6` / `4.4467` |
| `F1 oracle_route` / `F1 std` / `reord` | **`100.0%`** / `17.2%` / `17.2%` | **`100.0%`** / `7.8%` / `8.6%` | `0.0%` / `0.0%` / `0.0%` |
| `F1 iso` / `nb_iso` (ceiling `12.11%`) | **`56.2%`** / `11.7%` (`+44.5 pp`) | `12.5%` / `12.5%` (`0.0 pp`) | `8.6%` / `8.6%` |
| `F2_e2e` `M1 / M2 / M3–M5 / M6 / M7` | **`99.2% / 99.2%`** / `67.2%` / `68.0%` / `64.8%` | **`100.0% / 100.0% / 100.0% / 100.0% / 98.4%`** | `0.8% / 0% / 0% / 10.2% / 0%` |
| `F2_ctrl` `M1 / M4 / M5 / M6 / M7` | **`99.2% / 99.2% / 99.2% / 100.0% / 97.7%`** | **`100.0% / 100.0% / 100.0% / 100.0% / 98.4%`** | `0.8% / 0% / 0% / 10.2% / 0%` |
| `F3 typed` `joint / bal / sup / unsup / alias` | `68.0% / 98.8% / 97.6% / 100.0% / 86.3%` | `88.3% / 99.6% / 99.2% / 100.0% / 94.5%` | `0.0% / 54.2% / 8.3% / 100.0% / 50.0%` |
| `F3 learned` `joint / bal / surv / rest / alias` | `0.0% / 90.2% / 95.7% / 100.0% / 50.0%` | `0.0% / 89.0% / 99.2% / 100.0% / 51.6%` | `0.0% / 54.2% / 2.0% / 1.2% / 50.0%` |
| `P1–P7` | `T, T, F, F, T, T, T` | `T, T, —, —, T, T, T` | `F, —, —, —, —, —, T` |
| `ABL` `force_k16` / `payload_budget_2` | `0.0%` / `6.2%` | `0.0%` / `7.8%` | `0.0%` / `0.0%` |

*(Full `[64, 128, 256, 512]` curves and complete `04_w1b_routing_forensics.json` table are in `02_w1b_scoreboard.md`.)*

## 3. Exact Forensic Diagnosis (Code + Probe Evidence)

### Bottleneck A (PRIMARY — Causes `P3=F`, `P4=F`, and `F2 M3–M7` `99.2% -> 67.2%` Cliff): 2-Page Bucket Directory Collapse
In `meis_v5/arms.py:441–452`, whenever `len(terminals) > t_limit (8)`:
```python
live = sorted((i for i in terminals if terminal_allowed[i]),
              key=lambda i: records[i].header_token_ids[-1])
pages = [tuple(live[j:j + t_limit]) for j in range(0, len(live), t_limit)]
summaries = [tuple(records[i].header_token_ids[-1] for i in page) for page in pages]
bucket_keys = self.q1(_pool_ids(summaries, embedding))
bucket_logits = (conditional @ bucket_keys.T).float() / scale
```
Forensic probe `t246362` proves **100% of the `f1_isolated` and `f2_M4` error sits at this exact line**:
- **`c4_rtr` Pass-1 binding is ALREADY `100.0%` (`128/128` each on `f1_std_d1`, `f1_std_d2`, `f1_isolated`!)**.
- **Bucket accuracy & mean gold probability are stuck near coin flip**:
  - `f1_std_d1`: `bkt = 50.0%`, **`p_gold = 0.5001`**, `t|bkt = 31.3%`
  - `f1_std_d2`: `bkt = 51.6%`, **`p_gold = 0.5003`**, `t|bkt = 37.9%`
  - `f1_isolated`: `bkt = 53.1%`, **`p_gold = 0.5016`**, **`t|bkt = 100.0%`**
  - `f2_M4` (`16` terminals, 2 pages): `bkt = 68.0%`, **`p_gold = 0.5112`**, **`t|bkt = 100.0%`** (vs `M1`/`M2` `<= 2` terminals, NO bucketing: `99.2%`!).
- Why: Mean-pooling 8 raw LM token embeddings (`_pool_ids`) and reusing Pass-1 `self.q1` destroys key-membership information in `conditional` query space, leaving logits nearly flat (`p_gold ≈ 0.500–0.511`).
- **Secondary sub-finding on `f1_std`**: Unlike `f1_isolated`/`f2_M4` (`t|bkt = 100.0%`), `f1_std` shows **`t|bkt = 31.3% (d1) / 37.9% (d2)`** (still climbing rapidly: `std 0.0% @ u128 -> 3.1% @ u256 -> 17.2% @ u512`). Note `f1_std` draws random link keys from `range(128, 240)` (`112` keys) and `_binding_vectors` (`arms.py:290–303`) sums **all** hop keys along the chain (`keys[root] + keys[link1] (+ keys[link2])`) rather than isolating the leaf hop key.
- **Hypothesis cleanly FALSIFIED by probe**: Earlier code inspection spotted that `c4_rtr` runs an unsupervised Pass-1 `binding()` forward addition on `F2` (because `F2` sets `is_binding_header=True, role="terminal"`, while `stages["bind"]` requires `role=="binding"`). Testing zero-training `ablation="no_binding"` on `c4_rtr f2_M4` returned **identical** outputs (`em = 0.672 -> 0.672`, `bkt = 0.680 -> 0.680`, `p_gold = 0.5112 -> 0.5112`). Thus forward Pass-1 `binding()` noise is **NOT** the primary cause of the `M4` cliff — the 2-page bucket directory is. Gating Pass 1 on genuine `role=="binding"` records in train+eval remains worthwhile purely as architectural hygiene.

### Bottleneck B (PRIMARY — Causes `F3 learned aliasing = 50%` & `joint = 0%`): `Conv1d(k=3)` Receptive-Field Blindness
In `meis_v5/arms.py:245–257`, `encode_addresses` runs `nn.Conv1d(d, d, 3, padding=1)` followed by mean-pooling over header positions.
In raw emitted `f3_dv_000000` (`04_w1b_routing_forensics.json`, node `C`, length `11`):
- `step_1` (`C = A ∨ B`, valid=`True`, ans=`347`): `[16, 70, 70, 25, 10, 13, 71, **212**, 13, 102, **179**]`
- `step_2` (`C = A ∧ B`, valid=`False`, ans=`8/ABSTAIN`): `[16, 70, 70, 25, 10, 13, 71, **212**, 13, 102, **212**]`

Clause-group IDs sit at positions **`7` and `10`** (`distance = 3`). `Conv1d(k=3)` covers `{6, 7, 8}` and `{9, 10, 11}` — **disjoint receptive fields!** Consequently:
- `c4_rtr`: `vC = 0.4517` (`s1`) vs **`0.4543`** (`s2`), `abstain = 27.3%` vs `28.1%` (`s1` `em=72.7%`, `s2` `em=28.1%`).
- `direct_ptr`: `vC = 0.6960` (`s1`) vs **`0.6849`** (`s2`), `abstain = 10.9%` vs `14.1%` (`s1` `em=89.1%`, `s2` `em=14.1%`).
- Because `vC` cannot tell `g0 == g0` from `g0 != g1`, this single layer ALSO causes the `27.3% / 10.9%` false `NULL` abstentions on **`typed_alias_s1`** (`86.3% / 94.5%`).

### Secondary Observations
- **`full_causal` is learning, not collapsed**: On shortest-context `f2_M1`, `full_causal` reached **`tok_acc = 23.0%`**, **`answer_nll = 3.0625`** (vs `ln(240) = 5.4806`, diverse top-5 tokens), though `EM = 0.8%` (`P1 = False`) at `512u`.
- **`force_k16 = 0.0%` / `payload_budget_2 = 6.2–7.8%`**: Expected OOD behavior because Week-1b trains readers strictly with `k=1` teacher-routed spans (`NULL` if unsupported).

## 4. Proposed Week-1b-v2 Micro-Repair (`<= 1.0 GPU-h`, Same 3 Arms / `seed=501` or Targeted `c4_rtr + direct_ptr`)

1. **Payload-blind page directory encoder** (replaces `self.q1(_pool_ids(summaries, embedding))` in `arms.py:441–452`): dedicated bucket query projection `q_bucket` + payload-blind per-page directory representation capable of membership discrimination over 8 keys (keeping strict `O(N/B)` directory scaling without peeking at `valid_keys` or payloads).
2. **1-layer intra-header self-attention** (replaces `nn.Conv1d(d, d, 3, padding=1)` in `arms.py:245–257`, keeping `hdr_pos` and strict header-only scope, shared identically by `c4_rtr` and `direct_ptr`) so tokens at positions `7` and `10` can directly compare equality.
3. **Pass-1 hygiene gate**: Skip Pass-1 `binding()` addition in both train and eval when no genuine `role == "binding"` records exist (`F2`/`F3`), avoiding unused vector injection.

*(No edits to `meis_v5/*.py` have been made yet pending your Turn-3 ruling.)*

## 5. Questions for Turn-3 Ruling

1. **Approve Week-1b-v2 micro-repair (`<= 1.0 GPU-h`)?** Please advise on the **cleanest principled payload-blind page directory design** for `c4_rtr` (`arms.py:441–452`) — e.g., (a) max-pooled / DeepSets MLP / learned-query attention sketch over individual page key embeddings + dedicated `q_bucket` (or learned Bloom/hash projection), vs (b) public sorted-interval `(min_key, max_key)` summary, vs (c) exact-membership directory probe — bearing in mind Regime M generalization to semantic/arbitrary text keys where integer interval ordering does not exist!
2. **`f1_std` `t|bkt = 31.3% (d1) / 37.9% (d2)` diagnosis**: Even with `bHit = 100.0%`, `f1_std` lags `f1_isolated`/`f2_M4` (`t|bkt = 100.0%`). Do you attribute this mainly to (a) `_binding_vectors` summing *all* chained hop keys (`keys[root] + keys[link1] (+ keys[link2])`) instead of isolating the leaf hop key, (b) `512u` sample budget over `112` dynamic link keys (`128..239`, note `std` climbed `0% -> 3.1% -> 17.2%` from `u128 -> u512`), or both? Should Week-1b-v2 touch `_binding_vectors` now or change only the directory + intra-header attention first for clean attribution?
3. **`full_causal` horizon & multi-value `force_k16` / `payload_budget_2` contract**: Should Week-1b-v2 run `full_causal` to **`1024u`** (or keep `512u` matching the repair arms)? And for Week-1c confirmation, should `force_k16`/`payload_budget_2` remain disclosed as OOD under `k=1` teacher routing, or include a small fraction of mixed-`k` (`k > 1`) training batches?
4. **Formal stage gates**: Please confirm status of **`HOLD_12_SLOT_RERUN`**, **`REGIME_M_HOLD`**, and **`PAPER_OFF`** (plus any concrete pass criteria for Week-1b-v2 to unlock the Week-1c confirmation matrix).
