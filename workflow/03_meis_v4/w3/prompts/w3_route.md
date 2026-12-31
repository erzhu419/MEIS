# MEIS v4 Wave 3 · Worker `w3_route` (`vote.py` + `scout.py` + `budget.py`)

Please work and respond strictly in **English**.

## Mission
Implement Wave 3 Track 7C — the 10× Router Redesign:
- **R0** Exact Device-Resident GPU Voting (`vote.py`)
- **R1** Independent Semantic Page Scout (`scout.py`)
- **R2** Adaptive Semantic Coverage & Budget Controller (`budget.py`)

Read `workflow/03_meis_v4/attachments/MEIS_v4_wave3_dispatch.md` (§7.2 Router Sequence) and `hegelkv/v4/w3/contracts.py`, and inspect `hegelkv/v4/track2_recompress.py` (read-only!) for exact legacy voting tie-break/abstention semantics.

## Exclusive File Ownership (DO NOT edit any other files!)
Create ONLY:
1. `hegelkv/v4/w3/vote.py`
2. `hegelkv/v4/w3/scout.py`
3. `hegelkv/v4/w3/budget.py`
4. `hegelkv/tests/test_w3_route_budget.py`
5. `workflow/03_meis_v4/w3/report_route_budget.md`

## Hard Boundaries
- ZERO edits to `remapkv/`, `paper*/`, `phase*/`, `hegelkv/{interface.py,__init__.py,modules/,quotient/,sota_bench/,executor.py,train_eval.py,r6_qwen_adapter.py}`, existing `hegelkv/v4/*.py`, or `hegelkv/v4/w3/{__init__.py,contracts.py}`.
- Verify `git diff --name-only 744ff24 -- remapkv paper* phase* hegelkv/interface.py hegelkv/__init__.py hegelkv/modules hegelkv/quotient hegelkv/sota_bench hegelkv/executor.py hegelkv/train_eval.py hegelkv/r6_qwen_adapter.py` is empty before committing.
- Strictly zero gold/benchmark/evidence-recall leakage in router features or controllers.

## Exact Requirements

### 1. `hegelkv/v4/w3/vote.py` (R0 Exact GPU Voting)
- Device-resident integer histogram voting (`torch.zeros(..., dtype=torch.int32, device=device)` + `scatter_add_` / `bincount` — **NO `.tolist()` inside the hot voting path**, **NO Python `Counter`**, **NO unused `lm_head`/vocab projection**!).
- Exact semantics: one vote per eligible `(layer, head, page)` (deduped per slot), deterministic earlier-physical-page tie break (e.g., tie-breaking by `score * (N_pages + 1) - page_id` or stable sort on `(−votes, page_id)` on device!), preserve dense-layer abstention, mask ineligible pages strictly to `-1`.
- Export `gpu_vote_pages(per_slot_top_pages, eligible_pages, *, num_pages, page_cap=K_MAX_DEFAULT, slot_mask=None) -> Route` and `select_pages_gpu_from_scores(layer_head_page_scores, eligible_pages, *, top_k, page_cap=K_MAX_DEFAULT, dense_layer_mask=None) -> Route`.
- Include a fast `forward_question_hidden_no_lm_head(model, past_kv, question_ids, position_ids)` helper that collects routing scores without running `lm_head`.

### 2. `hegelkv/v4/w3/scout.py` (R1 Independent Semantic Page Scout)
- Persistent lightweight page directory: `Z_p ∈ R^{4 × 64}` per 64-token page (four 16-token subspans built from frozen shared token embeddings, L2-normalized pooled content, projected via learned 64-D linear/MLP adapter). At 256K tokens (4,096 pages), BF16 index bytes = `4096 * 4 * 64 * 2 = 2,097,152` bytes (2 MiB)! Record exact `index_bytes`.
- Question encoder: up to `8` subqueries `q_j ∈ R^{64}` (same shared projection; NO access to gold labels, benchmark IDs, or archive private fields).
- Flat GPU matrix-multiplication scorer (exact scan over up to 4,096 pages):
  `s(p) = Σ_j w_j max_t <q_j, Z_{p,t}> + λ s_lex(p)`
  with an exact sparse lexical unigram/BM25-style channel (`s_lex`) built strictly from public token IDs.
- Returns top-64 shortlist (charging any requested neighbor context pages against the same budget!) + `Route` (`k_max=32`, deduplicated before truncation).
- Include:
  - `build_synthetic_scout_data(n_scenes, *, seed=401, num_pages=64, page_size=64)`: disjoint entity families/templates/seeds for train/dev/val covering revision, historical, non-update, and associative hard negatives.
  - `train_scout_adapter(scout, train_scenes, *, steps=200, lr=3e-3, device="cpu")`: lightweight contrastive/InfoNCE trainer updating only the small adapter weights.
  - Frozen lexical baseline (`route_lexical_only`) and deterministic random-page foil (`route_random_foil`).

### 3. `hegelkv/v4/w3/budget.py` (R2 Adaptive Semantic Coverage & Budget Controller)
- Greedy nested marginal semantic coverage selector over candidate shortlist:
  `F(S) = Σ_j w_j max_{p∈S, t} [<q_j, Z_{p,t}>]_+`
  with redundancy penalty `-0.1 * max_{q∈S} [cos(z_p, z_q)]_+` at each step, counting neighbor pages against `K`.
- Produces strictly nested page sets `S_8 ⊆ S_16 ⊆ S_32` (`Route` for each `K ∈ {8, 16, 32}`).
- Public-feature-only adaptive budget controller `AdaptiveBudgetController`:
  - Allowed features ONLY: top-score gaps/margins, score entropy, subquery coverage at `K∈{8,16,32}`, lexical agreement, pairwise redundancy, session/page dispersion. Explicitly reject forbidden feature keys (`gold*`, `recall*`, `evidence*`, `benchmark*`, `suite*`, `world*`, `correct*`).
  - Decision rule: `K* = argmax_{K∈{8,16,32}} [P_hat(correct | x, K) - λ * T(K)]`, ties going to smaller `K`, with `calibrate_lambda(dev_features, dev_outcomes, target_mean_k=16.0)`.
- Include `shuffled_budget_control(chosen_ks, lengths, seed=401)` preserving the exact within-length `K` histogram as a falsifier.

### 4. Tests (`hegelkv/tests/test_w3_route_budget.py`)
Must pass 100% on CPU:
- Exact `vote.py` parity against a reference Python `Counter` + sorted tie-break implementation (including ties, duplicate votes within a single slot, empty route, masked ineligible pages, dense-layer abstention, GQA shapes).
- Assert zero `.tolist()` calls in `gpu_vote_pages` source/path (mock or inspect cleanly).
- `scout.py` 256K index size check (`<= 2 MiB` BF16 for `Z_p`), flat scan correctness, disjoint train/dev/val entity families, lexical-only & random-foil smoke, short CPU adapter training reduces contrastive loss and beats random foil.
- `budget.py` strict nesting `S_8 ⊆ S_16 ⊆ S_32`, redundancy penalty actually suppresses near-duplicate pages, forbidden-feature guard raises `ValueError`, `calibrate_lambda` achieves mean `K <= 16`, `shuffled_budget_control` preserves exact within-length histogram.

## Completion
1. Run `python3 -m pytest -q hegelkv/tests/test_w3_route_budget.py` and confirm 100% PASS.
2. Verify protected paths `0 diff vs 744ff24`.
3. Write concise English summary to `workflow/03_meis_v4/w3/report_route_budget.md`.
4. Commit all owned files on your branch `w3/route-budget` (do NOT merge or push).
