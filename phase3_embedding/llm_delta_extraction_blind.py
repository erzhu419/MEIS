"""PR-5 BLIND variant of the LLM-driven Δ_h extraction.

Closes two circularity concerns raised by the gpt-5.5 review:
  (a) the prompt does NOT mention the three kinds
      (in-vocab / orphan / contradictory); the LLM emits structure
      directly from raw NL.
  (b) the auxiliary-observation σ is fixed to a global default
      (SIGMA_FIXED) set by us, not emitted by the LLM; this removes
      the scoring-critical free parameter the reviewer flagged.

Everything else matches llm_delta_extraction_multiencoder.py: 3
independent translators, 4 Alice-Charlie NL hypotheses, PyMC NUTS
scored D(h, B). We report:
  - per-encoder |Δ_h|, D
  - per-hypothesis min D
  - rank stability under blind + fixed-σ conditions
  - rank agreement against the non-blind Table ``tab:llmgen-delta''
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
import urllib.error
from dataclasses import dataclass
from pathlib import Path

from _meis_keys import GPT_KEY, GEMINI_KEY, RUOLI_BASE_URL
from phase3_embedding.llm_delta_extraction import (
    BASE_SCHEMA_DESC, LLMEdit, _extract_json, build_extended_model, HYPOTHESES,
)

API_URL = f"{RUOLI_BASE_URL}/chat/completions"
SIGMA_FIXED = 0.5  # global default for auxiliary-observation sigma

ENCODERS = [
    {"name": "gpt-5.5",        "model": "gpt-5.5",                "key": GPT_KEY},
    {"name": "gpt-5.4-mini",   "model": "gpt-5.4-mini",           "key": GPT_KEY},
    {"name": "gemini-3.1-pro", "model": "gemini-3.1-pro-preview", "key": GEMINI_KEY},
]


BLIND_PROMPT = """\
You will receive a base belief network and a natural-language claim.
Your only task is to encode the claim as a STRUCTURED JSON edit to
the network.

{schema_desc}

Claim:
  "{hypothesis_nl}"

Respond in STRICT JSON with exactly the schema below. Do NOT include
any commentary, markdown, kind labels, or classification of the
claim --- only the structural edit the claim describes.

{{
  "new_latents": [
    {{
      "name": "<variable name>",
      "family": "Normal" | "LogNormal" | "HalfNormal" | "Beta" | "Categorical",
      "params": {{ "mu": ..., "sigma": ..., ... }},
      "parents": []
    }}
  ],
  "new_evidence": [
    {{
      "node": "<name of a latent or deterministic in the extended network>",
      "observation_value": <number>
    }}
  ]
}}

Rules:
- `new_latents` lists any new random variables the claim introduces
  that are not already in the base schema. Leave empty if the claim
  describes values of existing variables only.
- `new_evidence` lists soft observations supporting the claim: each
  is pinned to an existing or newly added node via `node` and
  `observation_value`. Do NOT emit a `sigma` --- the evaluator fixes
  all σ values to a global default; your sigmas will be ignored.
- Variable identifiers must be valid in the extended schema.
- Respond with ONLY the JSON; no prose.
"""


@dataclass
class BlindEdit:
    new_latents: list[dict]
    new_evidence: list[dict]
    raw: str


def _force_global_sigma(ev_list: list[dict]) -> list[dict]:
    """Strip any LLM-emitted sigma; install SIGMA_FIXED uniformly."""
    out = []
    for ev in ev_list:
        copy = dict(ev)
        copy["sigma"] = SIGMA_FIXED
        out.append(copy)
    return out


def call_blind_edit(hypothesis_nl: str, *, model: str, key: str,
                      seed: int = 0, timeout: int = 180) -> BlindEdit:
    prompt = BLIND_PROMPT.format(
        schema_desc=BASE_SCHEMA_DESC,
        hypothesis_nl=hypothesis_nl,
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content":
             "You are a probabilistic-modeling assistant. Always respond in"
             " strict JSON exactly matching the requested schema."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "seed": seed,
    }
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}",
                 "Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            data = _extract_json(content)
            return BlindEdit(
                new_latents=data.get("new_latents", []),
                new_evidence=_force_global_sigma(data.get("new_evidence", [])),
                raw=content,
            )
        except (urllib.error.HTTPError, urllib.error.URLError,
                json.JSONDecodeError, KeyError) as e:
            if attempt < 2:
                time.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(f"{model} blind edit failed: {e}")


def score_blind_edit(edit: BlindEdit, hypothesis_id: str, base_builder,
                      latent_var: str, *, seed: int = 0) -> dict:
    from phase3_embedding.claim_ranking_engine import ClaimSpec, ClaimRankingEngine
    llm_edit = LLMEdit(
        new_latents=edit.new_latents,
        new_evidence=edit.new_evidence,
        explanation="",
        raw=edit.raw,
    )
    builder = build_extended_model(base_builder, llm_edit, hypothesis_id)
    spec = ClaimSpec(
        name=hypothesis_id, summary="",
        build_model=builder,
        structural_additions=len(edit.new_latents),
    )
    engine = ClaimRankingEngine(
        build_base_model=base_builder,
        latent_var=latent_var,
        bic_n=30,
        draws=500, tune=400, random_seed=seed,
    )
    scored = engine.rank([spec])[0]
    return dict(
        composite=float(scored.composite),
        kl_drift=float(scored.kl_drift),
        structural_term=float(scored.structural_term),
        structural_additions=len(edit.new_latents),
    )


def main():
    from phase3_embedding.demo_claim_ranking import _build_base_alice_charlie
    out_dir = Path(__file__).parent / "runs" / "llm_delta_blind"
    out_dir.mkdir(parents=True, exist_ok=True)

    edits_cache = out_dir / "edits.json"
    cached = json.loads(edits_cache.read_text()) if edits_cache.exists() else {}

    print(f"BLIND multi-encoder Δ_h extraction (σ_fixed = {SIGMA_FIXED})")
    print(f"encoders: {[e['name'] for e in ENCODERS]}")
    print(f"hypotheses: {len(HYPOTHESES)}\n")

    all_rows = {}
    for hid, nl in HYPOTHESES:
        all_rows[hid] = {"nl": nl, "encoders": {}}
        for enc in ENCODERS:
            key = f"{hid}__{enc['name']}"
            if key in cached:
                ed_d = cached[key]
                edit = BlindEdit(
                    new_latents=ed_d["new_latents"],
                    new_evidence=ed_d["new_evidence"],
                    raw=ed_d.get("raw", ""),
                )
                print(f"  (cached)  {hid:<20} via {enc['name']:<16} "
                      f"|Δ|={len(edit.new_latents)} |E|={len(edit.new_evidence)}")
            else:
                print(f"  calling   {hid:<20} via {enc['name']:<16} ...",
                      flush=True, end=" ")
                t0 = time.time()
                edit = call_blind_edit(nl, model=enc["model"], key=enc["key"])
                cached[key] = dict(new_latents=edit.new_latents,
                                     new_evidence=edit.new_evidence,
                                     raw=edit.raw)
                edits_cache.write_text(json.dumps(cached, indent=2))
                print(f"[{time.time()-t0:5.1f}s] "
                      f"|Δ|={len(edit.new_latents)} |E|={len(edit.new_evidence)}")

            print(f"    scoring via NUTS...", flush=True, end=" ")
            t0 = time.time()
            try:
                score = score_blind_edit(edit, hid, _build_base_alice_charlie,
                                          latent_var="weight_A")
                print(f"[{time.time()-t0:5.1f}s] "
                      f"D={score['composite']:.3f} "
                      f"(|Δ|={score['structural_additions']}, "
                      f"KL={score['kl_drift']:.4f})")
            except Exception as e:
                print(f"FAILED: {e}")
                score = dict(composite=float("nan"), kl_drift=float("nan"),
                              structural_term=float("nan"),
                              structural_additions=len(edit.new_latents),
                              error=str(e))
            all_rows[hid]["encoders"][enc["name"]] = score

    (out_dir / "scored.json").write_text(json.dumps(all_rows, indent=2, default=str))

    print("\n" + "=" * 82)
    print(f"Blind (σ_fixed={SIGMA_FIXED}) per-hypothesis D across encoders")
    print("=" * 82)
    print(f"{'hypothesis':<20} {'gpt-5.5':>10} {'gpt-5.4-m':>10} "
          f"{'gemini':>10} {'min':>10} {'max':>10} {'CV':>7}")
    rank_rows = []
    for hid, nl in HYPOTHESES:
        row = all_rows[hid]["encoders"]
        vals = [row[e["name"]]["composite"] for e in ENCODERS]
        valid = [v for v in vals if v == v]
        if not valid:
            continue
        mn, mx = min(valid), max(valid)
        mean = sum(valid) / len(valid)
        cv = (mx - mn) / max(abs(mean), 1e-6)
        print(f"{hid:<20} {row['gpt-5.5']['composite']:>10.3f} "
              f"{row['gpt-5.4-mini']['composite']:>10.3f} "
              f"{row['gemini-3.1-pro']['composite']:>10.3f} "
              f"{mn:>10.3f} {mx:>10.3f} {cv:>6.1%}")
        rank_rows.append((hid, mn, mean))

    # Rankings
    def rank_by(key_fn):
        return sorted(HYPOTHESES, key=lambda h: key_fn(h[0]))

    rank_single = rank_by(lambda hid: all_rows[hid]["encoders"]["gpt-5.5"]["composite"])
    rank_min    = rank_by(lambda hid: min(all_rows[hid]["encoders"][e["name"]]["composite"]
                                            for e in ENCODERS
                                            if all_rows[hid]["encoders"][e["name"]]["composite"] ==
                                               all_rows[hid]["encoders"][e["name"]]["composite"]))

    print("\nRankings (low D = coherent):")
    print(f"  single (gpt-5.5): {[h[0] for h in rank_single]}")
    print(f"  min-over-encoders: {[h[0] for h in rank_min]}")

    # Expected tier order if metric respects the intuitive labelling:
    #   H2 (in-vocab) < H3 (orphan) < H1 (mild contradict) < H4 (heavy)
    expected = ["H2_denser_alice", "H3_zodiac",
                "H1_taller_alice", "H4_contradiction"]
    actual_min = [h[0] for h in rank_min]
    print(f"\nExpected intuitive tier order: {expected}")
    print(f"Actual blind min-D ranking:    {actual_min}")
    print(f"Match: {actual_min == expected}")


if __name__ == "__main__":
    main()
