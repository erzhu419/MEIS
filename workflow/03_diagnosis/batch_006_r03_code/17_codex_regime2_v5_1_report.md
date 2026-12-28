Implemented Stage 0A v5.1 in the three whitelisted files.

**The pretrained 4K composition oracle reached 68.75% (22/32), meeting the requested target.** The 16K result remains below the screening threshold.

### Live pretrained verification

Official Qwen2.5-1.5B-Instruct, BF16, CUDA, seed 99.

| Metric | 4K | 16K |
|---|---:|---:|
| Copy oracle | 28/32 | 23/32 |
| Assisted oracle | 14/32 | 7/32 |
| **Composition oracle** | **22/32 (68.75%)** | **19/32 (59.375%)** |
| Unrelated composition | 52/64 | 36/64 |
| Sparse frozen paired | 4/32 | 2/32 |
| Dense frozen paired | 3/32 | 2/32 |
| Sparse frozen unrelated | 26/64 | 6/64 |
| Dense frozen unrelated | 21/64 | 10/64 |
| Stripped evidence | 0/64 | 0/64 |
| KV immutability | PASS | PASS |
| Verification screen | **PASS** | **FAIL** |

The final layout uses two-token page offsets and additional separation between the prior and directive. All zero-adapter maximum logit differences were **0.0**.

### Validation

- Stage 0A CUDA pytest — **492 passed**
- Full CUDA pytest — **906 passed, 1 cuBLAS warning**
- Official tokenizer — **112 single-token vaults**, split 36/36/40
- **17,152** directive checks passed with 15 words and 18 Qwen tokens.
- All **16,129** default sequence lengths from 256 through 16,384 passed layout checks.

### Remaining limitations

The mandated F3a wording permits a comma-position shortcut scoring 100%. Cross-world frequency comparison with first-mention tie-breaking scores 75%. Both limitations are explicitly tested. The exact requested wording and rejection distribution were preserved.

The existing pilot gates remain unchanged. **Pilot qualification has not been achieved.**

### File integrity

- `git diff --check` passed.
- Frozen benchmark SHA-256 matches exactly.
- `core.py` and `rope_adapter.py` remain byte-identical to their starting versions.
- `git diff --name-only` includes the three whitelisted files plus the **pre-existing** `rope_adapter.py` modification, which I preserved.

No commit or push performed.