03_web_turn13_wave5_dossier.md文档02_wave5_final_scoreboard.md文档

[Repository Context: Repo: [https://github.com/erzhu419/MEIS](https://github.com/erzhu419/MEIS) | branch: meis-v4-deep-exploration | commit: bac4b178d350755363f5f139d6b68c2f7ddc1a26 | verified: https://github.com/erzhu419/MEIS/commit/bac4b178d350755363f5f139d6b68c2f7ddc1a26]

Wave 5 (Turn 12 closure protocol) is now 100% complete — 43/43 result JSONs, 0 unexpected errors, 0 skipped files, 0 PENDING panels, Tier-L read-only Codex Pass 2 DIFF-ONLY = PASS_P0_ZERO (after fixing the BRIGHT angle-bracket token mismatch 49/749 -> 0/749), protected boundaries 0 diff vs 744ff24 (mainline) and 4bf76e5 (w3/w4).

Repository: https://github.com/erzhu419/MEIS
Branch: meis-v4-deep-exploration
Code commit: fb22dd0
Results & Turn 13 dossier commit: bac4b178d350755363f5f139d6b68c2f7ddc1a26
(Paper writing remains OFF. Please respond concisely in English.)

Attached:
1. 03_web_turn13_wave5_dossier.md — full evidence-grounded Turn 13 delta summary & module inventory.
2. 02_wave5_final_scoreboard.md — complete 43-file reducer scoreboard with 10,000-draw paired bootstrap CIs (seed 611) and exact Clopper-Pearson intervals.

Key delta highlights:
- Track 9B B3_K1_Gsafe + FastPublicBindingIndex (3B BF16, seed 611): 6/6 quality cells PASS (1,024/1,024 worlds, 512/512 pairs, 0 stale, 0 perm changes; erased 0/64, swapped 0/128 across 16K/64K/262K). 16K true cold TTFT p50=112.58 ms (<180 ms PASS), p95=162.60 ms (<220 ms PASS), 13.94x TTFT & 2.66x cold 32-tok vs Full KV; 64K/262K warm TTFT=71.68/75.86 ms (flat O(1)); 262K floor=671.81 ms honestly pre-aborted cold claim. Shared multi-project archives PASS at 64K & 262K (99.61% exact, 0/128 unauthorized resolves, 128/128 abstentions).
- M1-M5 minimal reconstruction: 16K M1=M2=M3_neutral=M5_masked=100% (64/64) vs M4_competing=68.75% (44/64; 24/25 errors = other displayed code); neutral>competing and masked>competing both +31.25 pp [+20.31, +43.75], b=20, c=0, Holm p=7.63e-6 PASS (262K directional 100% vs 92.19%).
- Reader bottleneck (100 matched 16K NoLiMa, 1.5B & 3B): presentation_interference=True, reader_limitation=False on 6/6 pairs (+36-38 pp 1.5B, +13-14 pp 3B neutral vs replaced; needle-only 55%/43%).
- Halo falsifier: wrong_page_attribution=False, cross_boundary_context=True (0 pp centered vs +21 pp hit / +26 pp cov on split 16K; +15 pp hit on split 64K).
- Tracks 9A & 9C: S6 (L+E2 + colocation gate) & D1 honestly retired (failed dev/placement/KU/BRIGHT; root causes: Step-2 subword suffix inflation 25.2->66.3 support, and BRIGHT gate routing 82.2-99.1% queries to no-expansion strong branch). Retained W4 S3 (A7_assoc_expand) led sparse NoLiMa (1.5B 0.415/0.605/0.120, 3B 0.35/0.12), KU newest_64k (55.1%/F1 0.219), and #1 on BRIGHT 7-domain (nDCG@10=0.11345, Hit@16=0.3783; descriptive S3-S2=+0.01283 [+0.00051, +0.02499] 6/7 positive, S3-S6=+0.01612 7/7, S3-S8=+0.01853 7/7). D vs Gsafe replay 11/11 CIs span 0 (0.0000 coverage delta).

Please answer the 3 closure questions in Section 5 of the dossier: (1) ratify closing Wave 5 / code_stage_complete & locked module inventory (paper still OFF), (2) confirm whether any single non-negotiable empirical gap remains, and (3) define exact future claim boundaries for B3_K1 cold/warm speed, S3/A7 descriptive BRIGHT transfer, and the unified Presentation Interference thesis.

# Turn 13 — Final engineering closure ruling

**Approve code_stage_complete for MEIS-Reconstruct v4. No further GPU experiments are mandatory. Paper writing remains OFF.**

I reviewed both attachments and cross-checked the intervention logic, serving timers, experiment manifests and statistical reducer at pinned commit bac4b178.

## 1. Final module inventory — LOCKED

| Module | Final ruling | Engineering rationale |
| --- | --- | --- |
| Raw archive + FastPublicBindingIndex + B3_K1_Gsafe | **GRADUATE — structured core** | Six quality cells passed, causal state dependence established, retained 16K cold serving validated |
| S2 / A3_bm25 | **DEFAULT lexical** | Strong KU performance, negligible routing cost |
| S3 / A7_assoc_expand | **RETAIN optional sparse** | Best tested sparse associative retrieval and encouraging external transfer |
| D layout | **DEFAULT generic** | Simplest supported layout. All 11 replay intervals include zero |
| Gsafe | **LOCK for B3** | Validated structured reconstruction configuration |
| D0_halo16 / D0_nohalo | **KEEP dense tier** | Strong semantic recall, demonstrated boundary-sensitive behavior |
| S6 / E2, co-location gate, D1 | **RETIRE** | Failed quality, transfer or marginal-cost requirements |
| S1 / S7 / S9 | **RETIRE from deployment** | Insufficient incremental justification |

Keep all negative results and diagnostic implementations reproducible.

The important architectural conclusion is that **structured binding, associative retrieval and reader reconstruction deserve separate engineering decisions**. The evidence supports this modular design.

## 2. Is any non-negotiable empirical gap left?

**No, within the demonstrated scope.**

Wave 5 resolved the outstanding scientific questions, including the failure of my proposed two-step expansion architecture. That negative result deserves a permanent place in the engineering record.

I would make three zero-GPU accounting corrections before freezing the record.

- **Abstention denominator.** [The serving implementation](https://github.com/erzhu419/MEIS/blob/bac4b178d350755363f5f139d6b68c2f7ddc1a26/hegelkv/v4/w5/run_t9b_serving.py#L698-L714) invokes the same [default 16K negative fixture](https://github.com/erzhu419/MEIS/blob/bac4b178d350755363f5f139d6b68c2f7ddc1a26/hegelkv/v4/w5/fixture_r6_w5.py#L213-L225) in both shared runs. Report **128/128 resolver abstentions, 0/128 unauthorized resolutions**, separately from the 255/256 supported queries at each long length.
- **Completion accounting.** All 43 files and all top-level panels are resolved. The 16K evicted relative-speed endpoint remains PENDING because its matched native comparator is absent. Preserve the aggregate serving and intervention FAIL labels.
- **Protocol disclosure.** S6 triggered its development stop rule. Treat its subsequent confirmation runs as additional diagnostic evidence. Preserve the S3-specific post-hoc bootstrap readback since the committed standard reducer reports S6-centered contrasts.

None requires reopening the campaign.

## 3. Exact future claim boundaries

### A. B3_K1 — strongest engineering result

**Approved claim:** Frozen Qwen2.5-3B-Instruct achieved exact four-digit retrieval across all 1,024 evaluated structured worlds and 512 paired evaluations, including evicted-state conditions.

Erased and swapped controls establish dependence on authorized state. Payload permutation invariance was checked on the first 16 pairs per cell under three permutations.

| Retained length | Cold TTFT p50 | Warm TTFT p50 | Ruling |
| --- | --- | --- | --- |
| 16K | **112.58 ms** | 76.18 ms | Cold PASS |
| 64K | 206.02 ms | **71.68 ms** | Warm PASS |
| 262K | 753.42 ms | **75.86 ms** | Warm PASS |

- Approve **13.94× TTFT and 2.66× fixed-32-token speedup** exclusively for retained 16K versus native Full KV.
- Define cold as raw-text request processing with the model and tokenizer infrastructure resident.
- Describe warm latency as approximately flat over tested lengths. Asymptotic $O(1)$ remains unproven.
- Restrict exactness to the tested structured grammar. Reused fixture indices also preclude treating all 512 evaluations as independent population samples.

### B. S3/A7 — credible descriptive external transfer

**Retain this result prominently in the engineering inventory.**

S3 achieved the highest macro nDCG@10 (**0.11345**) and Hit@16 (**0.3783**) among five tested methods across seven BRIGHT domains.

I independently calculated an additional robustness check from the committed domain-level results.

| Comparison | Macro difference | Positive domains | Leave-one-domain-out range |
| --- | --- | --- | --- |
| S3 − page BM25 | +0.01283 | 6/7 | **+0.01055 to +0.01557** |
| S3 − document BM25 | +0.00862 | 3/7 | −0.00727 to +0.01959 |

The distinction matters. S3's improvement over matched page BM25 survives removing **any single domain**. Its advantage over document BM25 reverses when Earth Science is removed.

Approve **descriptive zero-tuning retrieval transfer over matched page BM25**. Preserve the exploratory designation, the seven fixed domains and the failed predeclared S6 endpoint. General BRIGHT superiority remains unsupported.

### C. Presentation Interference — strongest mechanistic discovery

**My recommended unified thesis is that evidence availability and evidence usability are distinct bottlenecks. Even with the correct evidence present, competing material in the reconstructed context can substantially impair generation.**

Three results support different parts of this mechanism.

| Experiment | Defensible conclusion |
| --- | --- |
| Structured M1–M5 | Competing payloads causally reduce paired accuracy by **31.25 pp** at fixed K16 coordinates. Masking them restores accuracy. Both contrasts survive Holm correction |
| NoLiMa reader intervention | Replacing non-evidence pages with neutral filler improves containment by **36–38 pp** on 1.5B and **13–14 pp** on 3B |
| Halo falsifier | Cross-boundary contextual information improves retrieval, especially for split evidence at 16K |

The particularly compelling finding is **24/25 erroneous structured worlds copied another displayed code**. Combined with the masked-payload recovery, this identifies a concrete interference mechanism.

Four boundaries remain essential.

- K1, K2 and neutral K16 all reached ceiling. **Content competition is established. Universal superiority of smaller K is unproven.**
- The 262K result is directional replication, with Holm $p=0.25$.
- The NoLiMa intervention reused 100 matched development items and oracle evidence placement. Its six conditions are correlated. Needle-only containment of 55%/43% also leaves substantial reader limitations.
- Halo supports a complementary retrieval mechanism. The strongest split-specific evidence is at 16K.

## Final decision

Wave 5 has reached a defensible stopping point. The structured serving architecture graduated, the minimal-reconstruction intervention identified a causal mechanism, the retained sparse expansion demonstrated descriptive external transfer, and the ambitious alternative failed transparently.

Freeze the implementation and preserve the complete evidence record. **Zero additional GPU jobs. No Wave 6 authorization. Paper writing OFF.**

**VERDICT: APPROVE_MEIS_V4_CODE_STAGE_COMPLETE — LOCK_MODULE_INVENTORY — CLOSE_WAVE5 — PAPER_OFF**

ChatGPT 可能会出错。请核查重要信息。
