"""One-shot adversarial review of paper_unified/main.tex by gpt-5.5.

Usage:
  python paper_unified/review_with_gpt55.py
  # writes paper_unified/review_gpt55.md
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

# Allow `from _meis_keys import ...` when run from anywhere
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from _meis_keys import GPT_KEY, RUOLI_BASE_URL  # noqa: E402

PAPER = Path(__file__).parent / "main.tex"
OUT = Path(__file__).parent / "review_gpt55.md"
MODEL = "gpt-5.5"

SYSTEM = """You are a senior NeurIPS/ICML area chair reviewing a paper.
You are skeptical but fair. You read carefully and call out specific
issues with section/equation/figure references. You do not pad with
generalities. You produce a review that the authors can act on.

Structure your review exactly as:

## Summary (3-5 sentences)
What the paper claims and what it actually delivers.

## Strengths (bullet list, max 6)
The genuinely strong elements. Be specific.

## Concerns
Numbered list. For EACH concern:
- title (one line),
- where in the paper (section / line / figure ref),
- the actual issue (what's wrong or missing),
- severity: BLOCKING / MAJOR / MINOR,
- concrete fix the authors could make.

## Questions to authors (max 5)
Sharp, unambiguous, answerable yes/no or with one number.

## Recommendation
Accept / Weak-accept / Borderline / Weak-reject / Reject + one line why.

Be terse. No filler. No "overall this is interesting work".
"""

USER_TEMPLATE = """Below is the LaTeX source of a research paper on
"Minimum Embedding Inference" — a method for scoring how well a
candidate scientific hypothesis fits a probabilistic-program belief
network, with a structural penalty derived from BIC.

Read it as a NeurIPS area chair. Pay particular attention to:
- Whether claims in the abstract/intro are supported by the experiments.
- Statistical rigor (sample sizes, test choices, multiple-comparisons).
- The four newly added intuition figures
  (\\ref{{fig:end-to-end-dataflow}}, \\ref{{fig:min-embedding-plane}},
   \\ref{{fig:D-vs-BIC}}, \\ref{{fig:llmgen-tier-ladder}}) — do they
  add information or just decorate?
- Proposition 1 — is the proof watertight or a sleight of hand?
- The "metric discovers coherence tier" claim (§4.6, §4.7) — is it
  earned, or does the LLM just declare what it produces?
- Whether the cross-family validation (§3.7, §4.4) genuinely defeats
  single-family sycophancy worries.

LaTeX source follows between <PAPER> tags.

<PAPER>
{paper}
</PAPER>
"""


def call_gpt(messages: list, *, max_tokens: int = 4000) -> str:
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.4,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"{RUOLI_BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {GPT_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}:\n{err}") from e
    data = json.loads(body)
    msg = data["choices"][0]["message"]["content"]
    print(f"  [{time.time()-t0:5.1f}s] {len(msg)} chars",
          f"(usage: {data.get('usage', {})})")
    return msg


def main():
    paper_src = PAPER.read_text()
    print(f"paper: {len(paper_src)} chars / "
          f"{paper_src.count(chr(10))} lines")
    print(f"reviewer model: {MODEL}")
    print(f"endpoint: {RUOLI_BASE_URL}\n")

    user_msg = USER_TEMPLATE.format(paper=paper_src)
    review = call_gpt(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=4000,
    )
    OUT.write_text(review)
    print(f"\nwrote {OUT} ({len(review)} chars)")


if __name__ == "__main__":
    main()
