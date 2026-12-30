# Tier-L Static Forensic Audit

**Result: 0 confirmed P0 bugs.** Several P1 findings affect benchmark validity or memory safety.

The audit was strictly read-only. No files were modified, and no Python, pytest, training, or inference was executed.

## P0 — Critical

None identified in the whitelisted implementation.

## P1 — Significant findings

| Location | Failure mechanism | Minimal fix |
|---|---|---|
| `sparse_qwen.py:295–299,341–346` | R6 late-layer recall captures the **first prompt token** for dynamic routing methods. That token cannot attend to the subsequent question. | Capture the final question token across all prompt chunks. Preserve the first sparse decode step for `quest_decode`. |
| `sparse_qwen.py:176–188,465` | CUDA SDPA permits quadratic math fallback when fused kernels are unavailable. A `[1,12,16384,16384]` FP32 score tensor alone occupies **12 GiB**. [PyTorch SDPA documentation](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html) | Require a supported fused backend or provide bounded causal query chunking. |
| `datasets.py:240–245` | Earlier evidence includes entire sessions even when precise marked turns exist. Unrelated pages can produce false stale-evidence hits. | Calculate earlier evidence pages from marked token spans, with session-level fallback. |
| `datasets.py:388–405` | If `{CHAR}` occurs in both the needle and question, the selected name enters the question and becomes the sole gold answer. This is an input-dependent leakage risk consistent with the [upstream implementation](https://github.com/adobe-research/NoLiMa/blob/main/evaluation/async_evaluate.py). Stock incidence remains unverified. | Reject ambiguous templates or preserve explicit non-character gold answers. |
| `metrics.py:80–97` | `25 minutes and 50 seconds (or 25:50)` becomes one normalized reference. Either valid alternative alone fails substring matching and loses token credit. | Parse explicit alternatives before normalization and score the best match. |

## P2 — Secondary findings

- **`metrics.py:31`** — The fallback regex accepts `0042` from `00421`. Use `(?<![0-9])([0-9]{4})(?![0-9])` to retain embedded codes such as `x9000y`.
- **`sparse_qwen.py:331–333`** — A single-token question triggers immediate sparse routing despite a nonempty prefix. Multi-token question prefill is correct.
- **`r6_qwen_adapter.py:620,826`** — Default CLI behavior is preserved, but strict backward compatibility is incomplete. The report gains `eval_split`, and private callers now require that argument.
- **`r6_qwen_adapter.py:814–815,930–933`** — Identical checkpoint and JSON output paths can overwrite saved weights. Reject resolved path collisions.

## Checklist verification

| Area | Static assessment |
|---|---|
| Frozen boundary | **PASS.** Requested `git diff 6b63f81 -- …` returned zero output and exit code 0. Adapter diff inspected. No `remapkv` reference in `sparse_qwen.py`. |
| Quest | **PASS.** Layers 0–1 default dense for all four specified methods. Envelope formula matches the [official implementation](https://github.com/mit-han-lab/Quest/blob/main/evaluation/quest_attention.py) and [paper](https://arxiv.org/abs/2406.10774). Multi-token dense prefill and sparse decode are implemented. |
| GQA and hierarchy | **PASS.** Heads map through `h // 6`. Parent extrema provide admissible bounds. `valid.sum()` excludes padded nodes from `j_rt` (`sparse_qwen.py:48–112`). |
| SnapKV and Mean-Key | **PASS.** Question-only observation, prefix pooling, page summation, static selection and eligible-only rankings are implemented. Page 0 remains a visible sink but cannot win remote selection. |
| Exclusion | **PASS by dataflow.** Compaction precedes contextualization. Excluded metadata slots are zeroed, and attention gathers only permitted rows across all methods. Poisoned excluded K/V cannot contribute through multiplication by zero. |
| R6 eviction | **PASS internally.** Neutral replacement, exclusion set and reaffirm/revise ordering agree with the adapter (`datasets.py:153–178`, `r6_qwen_adapter.py:121–146`). |
| External datasets | **PARTIAL.** Token offsets are computed after encoding, and evidence flags are not serialized into prompts. See P1 findings. |
| Checkpoint isolation | **PASS.** Training explicitly requests `train`, evaluation defaults to `dev`, and checkpoint loading rejects nonzero steps (`r6_qwen_adapter.py:531,883–898`). |
| MEIS bridge | **PASS internally.** Valid chosen `Kind.LEAF` only, world-indexed routes, zero dense layers and direct `telemetry.peaks["joint_route"]` reporting (`run_sota_eval.py:120–139,158–191`). |
| Transformers compatibility | **PASS statically.** `[1,T]` positions, RoPE broadcasting, RMSNorm and FP32 attention accumulation match [Transformers 5.12.1 Qwen2](https://github.com/huggingface/transformers/blob/v5.12.1/src/transformers/models/qwen2/modeling_qwen2.py). Online self-attention prevents wholly masked rows. |

## Test suite quality

Seven test functions, eight parameterized cases.

| Test | Assessment |
|---|---|
| Quest envelope | Strong independent formula comparison. |
| Hierarchical Quest | Strong bound and ragged-node accounting checks. |
| Exclusion | Strong exact-logit perturbation assertions across methods. NaN poisoning covers prompt logits only. |
| HF equivalence | Meaningful dense and all-page comparisons. |
| SnapKV / Mean-Key | Partial. Deterministic arbitrary eligible selections could pass. |
| MEIS checkpoint / leakage | Partial. Same-seed zero-step restoration, empty forced lists and arbitrary positive `j_rt` can satisfy assertions (`test_sota_bench.py:195–226,271–274`). |
| External datasets / metrics | Partial. Missing parenthetical alternatives, longer digit runs and ambiguous `{CHAR}` templates. |

**Verification limits:** `stage0a_benchmark.py` and the telemetry implementation fall outside the exact whitelist. Independent confirmation of their answer and peak semantics is therefore unavailable. Exact numerical invariance and CUDA execution remain untested under the requested static-only constraints.

VERDICT: PASS_P0_ZERO