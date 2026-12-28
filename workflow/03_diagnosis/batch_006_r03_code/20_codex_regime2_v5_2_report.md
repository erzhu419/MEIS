## Stage 0A v5.2 implemented

All changes are confined to the four whitelisted files.

- **Benchmark** — Symmetric templates, split-disjoint verbs, balanced entity and archive placement, neutral prefixes, complete writer redaction, and fresh-payload rebinding.
- **Adapter** — Magnitude-matched smooth gate, both solver paths, dual prefill, common-future writer splicing, and hard directive-page exclusion.
- **Runner** — Training-derived mean state, oracle competence enforcement, C0 evidence removal and loss monitoring, fail-closed resource verification, longitudinal telemetry, and separate screening and feasibility gates.
- **Tests** — Expanded regression coverage, including synthetic end-to-end overfitting.

### Verification

| Check | Result |
|---|---:|
| Stage 0A pytest | **491 passed, 4 skipped** |
| Full ReMapKV pytest | **832 passed, 77 skipped** |
| Official Qwen2.5 directive tokenization | 17 tokens, 14 words |
| Prior-half heuristic | 54.6875% |
| Evicted prediction exchange | 128/128 |
| C0, zero-state, training-mean paired accuracy | 0/64 each |
| Synthetic overfit and fresh rebinding | 100% each |
| `git diff --check` | PASS |
| Both frozen SHA-256 hashes | PASS |

### Caveats

- **Character-level shortcut remains.** The prescribed `enabled`/`disabled` pair differs by one character. Word- and token-position shortcuts score exactly 50%, but the shorter-clause character heuristic scores 75% on test. I preserved the exact requested verbs.
- CUDA and local pretrained Qwen weights were unavailable. CUDA Graph execution and pretrained oracle competence remain unverified. The live tokenizer checks and CPU integrity tests passed.

The factorial is wired through `--directive-kv`, `--writer-gate`, and automatic `screen_gate` evaluation on merged reports.

**No commits, pushes, archived-result edits, or remote jobs were performed.**