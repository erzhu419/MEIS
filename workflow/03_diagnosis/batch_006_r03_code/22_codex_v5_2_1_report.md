## Stage 0A v5.2.1 implemented

- **S12 templates** — Applied the exact header, six verb pairs, active single-subject directives, and corrected token spans.
- **P1-2** — Both screening gates require explicit positive request certification in recurrent reports and matching verification records.
- **P1-3** — Enforced integer outcome counts, even permutation flips, exact swap loss/gain identities, and C0 redaction and rebinding invariants.
- **P2-1** — Tightened the loss-floor tolerance to `1e-6`. Regression tests reject `0.129900` and accept `0.129965`.

### Verification

| Check | Result |
|---|---|
| RTX 4060 CUDA pytest | **599 passed, 0 failed** |
| Official Qwen directive length | 13 tokens throughout |
| Alphabetical and token-ID ordering | Exactly 50/50 across all splits |
| Structural and lexical shortcut regressions | PASS |
| `git diff --check` | PASS |
| All three frozen SHA-256 hashes | PASS |
| Modified-file whitelist | Exactly three files |

The official tokenizer checks covered all 192 seed-78 pairs across train, dev, and test. The pretrained composition-oracle scores remain your supplied live measurements.

No commits, pushes, or remote jobs were performed.