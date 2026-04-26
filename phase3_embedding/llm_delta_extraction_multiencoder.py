"""Representation-invariance experiment for D(h, B).

Runs the §4.7 LLM-driven Δ_h extraction with THREE independent
translators (gpt-5.5, gpt-5.4-mini, gemini-3.1-pro-preview) on each
of the four Alice-Charlie NL hypotheses, then reports:
  - per-encoder |Δ_h| and D(h, B)
  - per-hypothesis min D across encoders
  - per-hypothesis CV of D across encoders
  - whether the single-encoder ranking matches the min-D ranking

This closes the representation-invariance gap flagged by gpt-5.5's
review: the claim is no longer ``the metric respects the LLM's
declared tier'' (single encoder), but ``the minimum-over-admissible-
encodings metric respects the LLM's declared tier''.

Usage:
  python -m phase3_embedding.llm_delta_extraction_multiencoder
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
    BASE_SCHEMA_DESC, HYPOTHESIS_PROMPT, HYPOTHESES, LLMEdit,
    _extract_json, build_extended_model,
)


API_URL = f"{RUOLI_BASE_URL}/chat/completions"

ENCODERS = [
    {"name": "gpt-5.5",          "model": "gpt-5.5",                "key": GPT_KEY},
    {"name": "gpt-5.4-mini",     "model": "gpt-5.4-mini",           "key": GPT_KEY},
    {"name": "gemini-3.1-pro",   "model": "gemini-3.1-pro-preview", "key": GEMINI_KEY},
]


def call_llm_edit_any(hypothesis_nl: str, *, model: str, key: str,
                       seed: int = 0, timeout: int = 180) -> LLMEdit:
    prompt = HYPOTHESIS_PROMPT.format(
        schema_desc=BASE_SCHEMA_DESC,
        hypothesis_nl=hypothesis_nl,
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content":
                "You are a probabilistic-modeling assistant. Always respond"
                " in strict JSON exactly matching the requested schema."},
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
            return LLMEdit(
                new_latents=data.get("new_latents", []),
                new_evidence=data.get("new_evidence", []),
                explanation=data.get("explanation", ""),
                raw=content,
            )
        except (urllib.error.HTTPError, urllib.error.URLError,
                json.JSONDecodeError, KeyError) as e:
            if attempt < 2:
                time.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(f"{model} edit failed: {e}")


def score_edit(edit: LLMEdit, hypothesis_id: str, base_builder,
                latent_var: str, *, seed: int = 0) -> dict:
    from phase3_embedding.claim_ranking_engine import ClaimSpec, ClaimRankingEngine
    builder = build_extended_model(base_builder, edit, hypothesis_id)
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
        new_latents=edit.new_latents,
        new_evidence=edit.new_evidence,
    )


def main():
    from phase3_embedding.demo_claim_ranking import _build_base_alice_charlie
    out_dir = Path(__file__).parent / "runs" / "llm_delta_multiencoder"
    out_dir.mkdir(parents=True, exist_ok=True)

    edits_cache = out_dir / "edits.json"
    cached = json.loads(edits_cache.read_text()) if edits_cache.exists() else {}

    print(f"Multi-encoder LLM-driven Δ_h extraction on Alice-Charlie")
    print(f"encoders: {[e['name'] for e in ENCODERS]}")
    print(f"hypotheses: {len(HYPOTHESES)}\n")

    all_rows = {}
    for hid, nl in HYPOTHESES:
        all_rows[hid] = {"nl": nl, "encoders": {}}
        for enc in ENCODERS:
            key = f"{hid}__{enc['name']}"
            if key in cached:
                edit_d = cached[key]
                edit = LLMEdit(
                    new_latents=edit_d["new_latents"],
                    new_evidence=edit_d["new_evidence"],
                    explanation=edit_d.get("explanation", ""),
                    raw=edit_d.get("raw", ""),
                )
                print(f"  (cached)  {hid:<20} via {enc['name']:<16} "
                      f"|Δ|={len(edit.new_latents)} "
                      f"|E|={len(edit.new_evidence)}")
            else:
                print(f"  calling   {hid:<20} via {enc['name']:<16} ...",
                      flush=True, end=" ")
                t0 = time.time()
                edit = call_llm_edit_any(nl, model=enc["model"],
                                           key=enc["key"])
                cached[key] = dict(new_latents=edit.new_latents,
                                     new_evidence=edit.new_evidence,
                                     explanation=edit.explanation,
                                     raw=edit.raw)
                edits_cache.write_text(json.dumps(cached, indent=2))
                print(f"[{time.time()-t0:5.1f}s] "
                      f"|Δ|={len(edit.new_latents)} |E|={len(edit.new_evidence)}")

            print(f"    scoring via NUTS...", flush=True, end=" ")
            t0 = time.time()
            try:
                score = score_edit(edit, hid, _build_base_alice_charlie,
                                     latent_var="weight_A")
                print(f"[{time.time()-t0:5.1f}s] D={score['composite']:.3f} "
                      f"(|Δ|={score['structural_additions']}, "
                      f"KL={score['kl_drift']:.4f})")
            except Exception as e:
                print(f"FAILED: {e}")
                score = dict(composite=float("nan"), kl_drift=float("nan"),
                              structural_term=float("nan"),
                              structural_additions=len(edit.new_latents),
                              new_latents=edit.new_latents,
                              new_evidence=edit.new_evidence,
                              error=str(e))
            all_rows[hid]["encoders"][enc["name"]] = score

    (out_dir / "scored.json").write_text(json.dumps(all_rows, indent=2,
                                                    default=str))

    print("\n" + "=" * 78)
    print("Per-hypothesis D across encoders")
    print("=" * 78)
    print(f"{'hypothesis':<25} {'gpt-5.5':>12} {'gpt-5.4-m':>12} "
          f"{'gemini-3.1':>12} {'min':>10} {'max':>10} {'CV':>8}")
    for hid, nl in HYPOTHESES:
        row = all_rows[hid]["encoders"]
        vals = [row[e["name"]]["composite"] for e in ENCODERS]
        valid = [v for v in vals if v == v]  # filter NaN
        if not valid:
            continue
        mn, mx = min(valid), max(valid)
        mean = sum(valid) / len(valid)
        cv = (mx - mn) / max(abs(mean), 1e-6)
        print(f"{hid:<25} "
              f"{row['gpt-5.5']['composite']:>12.3f} "
              f"{row['gpt-5.4-mini']['composite']:>12.3f} "
              f"{row['gemini-3.1-pro']['composite']:>12.3f} "
              f"{mn:>10.3f} {mx:>10.3f} {cv:>7.1%}")

    # Rankings
    def rank_by(key_fn):
        return sorted(HYPOTHESES, key=lambda h: key_fn(h[0]))

    rank_single = rank_by(lambda hid: all_rows[hid]["encoders"]["gpt-5.5"]["composite"])
    rank_min    = rank_by(lambda hid: min(
        all_rows[hid]["encoders"][e["name"]]["composite"] for e in ENCODERS
        if all_rows[hid]["encoders"][e["name"]]["composite"] == all_rows[hid]["encoders"][e["name"]]["composite"]
    ))
    rank_mean   = rank_by(lambda hid: sum(
        all_rows[hid]["encoders"][e["name"]]["composite"] for e in ENCODERS
        if all_rows[hid]["encoders"][e["name"]]["composite"] == all_rows[hid]["encoders"][e["name"]]["composite"]
    ) / sum(1 for e in ENCODERS if all_rows[hid]["encoders"][e["name"]]["composite"] == all_rows[hid]["encoders"][e["name"]]["composite"]))

    print("\nRankings (low D = coherent):")
    print(f"  single-encoder (gpt-5.5): {[h[0] for h in rank_single]}")
    print(f"  min-over-encoders:        {[h[0] for h in rank_min]}")
    print(f"  mean-over-encoders:       {[h[0] for h in rank_mean]}")

    out_path = out_dir / "summary.txt"
    with out_path.open("w") as f:
        f.write(f"Multi-encoder Δ_h extraction summary ({len(ENCODERS)} encoders)\n\n")
        for hid, nl in HYPOTHESES:
            row = all_rows[hid]["encoders"]
            f.write(f"{hid} ({nl[:60]})\n")
            for e in ENCODERS:
                s = row[e["name"]]
                f.write(f"  {e['name']:<18} |Δ|={s['structural_additions']} "
                        f"KL={s['kl_drift']:.4f} D={s['composite']:.3f}\n")
            vals = [row[e["name"]]["composite"] for e in ENCODERS
                    if row[e["name"]]["composite"] == row[e["name"]]["composite"]]
            if vals:
                f.write(f"  min D={min(vals):.3f}  mean D={sum(vals)/len(vals):.3f}\n\n")
    print(f"\nSummary written to {out_path}")


if __name__ == "__main__":
    main()
