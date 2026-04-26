"""A2: min-over-encoders D scoring on the three constructed benchmarks
(Alice-Charlie, Noh, Eastern Han).

Replaces the hand-coded ClaimSpec builders with LLM-emitted ones, so
the reported D values for the three benchmark tables become min over
$\geq 3$ independent translators, addressing the encoding-invariance
concern at the benchmark level (not just on §4.7's LLM-gen
hypotheses).

Usage:
  python -m phase3_embedding.multi_encoder_benchmarks
"""

from __future__ import annotations

import json
import time
import urllib.request
import urllib.error
from dataclasses import dataclass
from pathlib import Path

from _meis_keys import GPT_KEY, GEMINI_KEY, RUOLI_BASE_URL
from phase3_embedding.llm_delta_extraction import (
    LLMEdit, _extract_json, build_extended_model,
)

API_URL = f"{RUOLI_BASE_URL}/chat/completions"

ENCODERS = [
    {"name": "gpt-5.5",        "model": "gpt-5.5",                "key": GPT_KEY},
    {"name": "gpt-5.4-mini",   "model": "gpt-5.4-mini",           "key": GPT_KEY},
    {"name": "gemini-3.1-pro", "model": "gemini-3.1-pro-preview", "key": GEMINI_KEY},
]


# -----------------------------------------------------------------------------
# Per-benchmark schema descriptions for the LLM
# -----------------------------------------------------------------------------

ALICE_CHARLIE_SCHEMA = """\
Base belief network B (Alice-Charlie):
  Latents:
    height_A      : Normal(170, 10)
    height_B      : Normal(175, 5)
    height_C      : Normal(175, 5)
    theta_A, theta_B, theta_C : Normal(1010, 30)  (body density kg/m^3)
    shoe_A, shoe_B, shoe_C   : Normal(43, 1)
    foot_coef     : LogNormal
    soil_stiffness: HalfNormal

  Deterministic:
    weight_A = theta_A * (height_A/100)^3   (and B, C similarly)
    foot_area_A = foot_coef * shoe_A         (and B, C)
    pressure_A = weight_A / foot_area_A      (and B, C)

  Observations:
    Alice/Bob/Charlie shoe equality observed.
    Footprint depth observed: depth_A - depth_C = 0.15 cm.

Target latent: weight_A.
"""

NOH_SCHEMA = """\
Base belief network B (Noh-theatre gender monopoly):
  Latents (each Beta in [0,1], higher = more important explanation):
    ritual_role        : Beta(6, 2)   — priestly/ritual-role explanation
    blood_taboo        : Beta(3, 2.5) — Shinto/Buddhist blood-pollution taboo
    shogunate_ban_effect: Beta(2, 6)  — 1629 Tokugawa Kabuki ban spillover

  Observed proxy facts:
    obs_nyonin_kekkai     ~ Beta(...) observed=0.6   (some shrines had nyonin-kekkai)
    obs_okina_purification ~ Beta(...) observed=0.85 (Okina ceremony purifies)
    obs_shogunate_scope   ~ Beta(...) observed=0.15 (1629 ban targeted Kabuki, not Noh)

  Deterministic:
    p_banned = sigmoid(2.5 * ritual_role + 1.8 * blood_taboo + 0.8 * shogunate - 2.0)

  Observation:
    women_banned_historical ~ Bernoulli(p_banned), observed = 1.

Target latent: p_banned.
"""

EASTERN_HAN_SCHEMA = """\
Base belief network B (Eastern Han early-emperor death):
  Latents (each Beta in [0,1], higher = more important explanation):
    lead_poisoning_strength    : Beta(4, 3)   — chronic lead exposure from imperial vessels
    political_stress_strength  : Beta(5, 2)   — eunuch / consort-kin political violence
    incest_bottleneck_strength : Beta(3, 4)   — intra-clan consanguineous marriage

  Observed proxies:
    obs_lead_vessels   ~ Beta(...) observed=0.55
    obs_purge_deaths   ~ Beta(...) observed=0.80
    obs_genealogy      ~ Beta(...) observed=0.50

  Deterministic:
    p_young_death = sigmoid(1.6 * lead + 1.9 * stress + 1.5 * incest - 2.5)

  Observation:
    young_death_historical ~ Bernoulli(p_young_death), observed = 1.

Target latent: p_young_death.
"""


BENCHMARKS = [
    {
        "name":   "alice_charlie",
        "schema": ALICE_CHARLIE_SCHEMA,
        "build_base_module": "phase3_embedding.demo_claim_ranking",
        "build_base_attr":   "_build_base_alice_charlie",
        "target_latent":     "weight_A",
        "claims": [
            ("h_feet",   "Alice has smaller feet (smaller foot area)"),
            ("h_denser", "Alice's body density is 5 percent higher than the population average"),
            ("h_taller", "Alice is 5 cm taller than Charlie (height_A higher than height_C)"),
            ("h_zodiac", "Alice was born in the Year of the Tiger and Charlie in the Year of the Rat (orphan claim, not on any causal path to weight)"),
        ],
    },
    {
        "name":   "noh_theater",
        "schema": NOH_SCHEMA,
        "build_base_module": "phase3_embedding.benchmarks.noh_theater",
        "build_base_attr":   "build_base_model",
        "target_latent":     "p_banned",
        "claims": [
            ("h_priestly",  "Noh women were banned because the art's priestly/ritual role required ritual purity (ritual_role is high)"),
            ("h_blood",     "Banned because of Shinto/Buddhist blood-pollution taboo (blood_taboo is high)"),
            ("h_shogunate", "Banned because of spillover from the 1629 Tokugawa shogunate ban on Kabuki (shogunate_ban_effect is high)"),
            ("h_voice",    "Banned because female voices are physiologically unsuitable for Noh (voice-fit, ORPHAN: not on any causal path to p_banned)"),
        ],
    },
    {
        "name":   "eastern_han",
        "schema": EASTERN_HAN_SCHEMA,
        "build_base_module": "phase3_embedding.benchmarks.eastern_han",
        "build_base_attr":   "build_base_model",
        "target_latent":     "p_young_death",
        "claims": [
            ("h_polit",   "Eunuch and consort-kin factional violence shortened emperor lifespans (political_stress_strength is high)"),
            ("h_lead",    "Chronic lead poisoning from imperial vessels (lead_poisoning_strength is high)"),
            ("h_incest",  "Genetic bottleneck from repeated intra-clan consanguineous marriage (incest_bottleneck_strength is high)"),
            ("h_orphan",  "Inauspicious palace fengshui orientation and unlucky-day count drove emperors to die young (ORPHAN: palace_orientation and unfortunate_day_count are NOT on any causal path to p_young_death)"),
        ],
    },
]


PROMPT_TEMPLATE = """\
You will receive a base belief network and an NL hypothesis. Encode
the hypothesis as a STRUCTURED JSON edit to the network.

{schema}

NL hypothesis:
  "{nl}"

Reply in STRICT JSON exactly:
{{
  "new_latents": [
    {{
      "name":   "<varname>",
      "family": "Normal" | "LogNormal" | "HalfNormal" | "Beta" | "Categorical",
      "params": {{ "mu": ..., "sigma": ..., "alpha": ..., "beta": ... }},
      "parents": []
    }}
  ],
  "new_evidence": [
    {{
      "node":              "<latent or deterministic name>",
      "observation_value": <number>,
      "sigma":             <number>
    }}
  ]
}}

Rules:
- If the claim is consistent with existing latents, do NOT add new
  latents; add a new_evidence pulling the relevant existing latent
  toward a value that supports the claim, with sigma = 0.05.
- If the claim describes an entirely new variable d-separated from
  the target latent (an orphan claim), declare new_latents whose
  parents are [], and add new_evidence on the new latent only.
  Do NOT touch existing latents.
- Variable identifiers must exist in the schema or new_latents.
- Reply with ONLY the JSON; no prose.
"""


def call_one(schema: str, nl: str, *, model: str, key: str,
              seed: int = 0, timeout: int = 180) -> LLMEdit:
    prompt = PROMPT_TEMPLATE.format(schema=schema, nl=nl)
    payload = {
        "model": model,
        "messages": [
            {"role": "system",
             "content": "You are a probabilistic-modeling assistant. "
                        "Always respond in strict JSON exactly matching "
                        "the requested schema."},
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
                explanation="",
                raw=content,
            )
        except (urllib.error.HTTPError, urllib.error.URLError,
                json.JSONDecodeError, KeyError) as e:
            if attempt < 2:
                time.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(f"{model} failed: {e}")


def score_one(edit: LLMEdit, hypothesis_id: str, base_builder,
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
    )


def import_builder(module_path: str, attr: str):
    import importlib
    mod = importlib.import_module(module_path)
    return getattr(mod, attr)


def main():
    out_dir = Path(__file__).parent / "runs" / "multi_encoder_benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "edits.json"
    cached = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    all_results = {}
    for bench in BENCHMARKS:
        bname = bench["name"]
        print(f"\n{'='*70}\nBenchmark: {bname}")
        base_builder = import_builder(bench["build_base_module"],
                                        bench["build_base_attr"])
        all_results[bname] = {}

        for cid, nl in bench["claims"]:
            all_results[bname][cid] = {"nl": nl, "encoders": {}}
            for enc in ENCODERS:
                key_str = f"{bname}__{cid}__{enc['name']}"
                if key_str in cached:
                    ed = cached[key_str]
                    edit = LLMEdit(new_latents=ed["new_latents"],
                                    new_evidence=ed["new_evidence"],
                                    explanation="", raw=ed.get("raw", ""))
                    print(f"  (cached)  {cid:<14} via {enc['name']:<16} "
                          f"|Δ|={len(edit.new_latents)} "
                          f"|E|={len(edit.new_evidence)}")
                else:
                    print(f"  calling   {cid:<14} via {enc['name']:<16}",
                          flush=True, end=" ")
                    t0 = time.time()
                    edit = call_one(bench["schema"], nl,
                                      model=enc["model"], key=enc["key"])
                    cached[key_str] = dict(new_latents=edit.new_latents,
                                            new_evidence=edit.new_evidence,
                                            raw=edit.raw)
                    cache_path.write_text(json.dumps(cached, indent=2))
                    print(f"[{time.time()-t0:5.1f}s] |Δ|={len(edit.new_latents)} "
                          f"|E|={len(edit.new_evidence)}")
                t0 = time.time()
                try:
                    s = score_one(edit, f"{bname}_{cid}",
                                    base_builder, bench["target_latent"])
                    print(f"      D={s['composite']:8.3f}  "
                          f"(|Δ|={s['structural_additions']}, "
                          f"KL={s['kl_drift']:.4f})  "
                          f"[{time.time()-t0:.1f}s]")
                except Exception as e:
                    print(f"    score FAIL: {e}")
                    s = dict(composite=float("nan"), kl_drift=float("nan"),
                              structural_term=float("nan"),
                              structural_additions=len(edit.new_latents),
                              error=str(e))
                all_results[bname][cid]["encoders"][enc["name"]] = s

        # Per-benchmark summary
        print(f"\n  --- {bname} multi-encoder D summary ---")
        for cid, nl in bench["claims"]:
            row = all_results[bname][cid]["encoders"]
            vals = [row[e["name"]]["composite"] for e in ENCODERS
                    if row[e["name"]]["composite"] == row[e["name"]]["composite"]]
            if not vals:
                continue
            print(f"  {cid:<14} {vals}  min={min(vals):.3f} mean={sum(vals)/len(vals):.3f}")

    (out_dir / "all_results.json").write_text(json.dumps(all_results, indent=2,
                                                           default=str))

    print(f"\n{'='*70}\nFinal min-over-encoders rankings:")
    for bench in BENCHMARKS:
        bname = bench["name"]
        rows = []
        for cid, nl in bench["claims"]:
            row = all_results[bname][cid]["encoders"]
            vals = [row[e["name"]]["composite"] for e in ENCODERS
                    if row[e["name"]]["composite"] == row[e["name"]]["composite"]]
            if vals:
                rows.append((cid, min(vals)))
        rows.sort(key=lambda x: x[1])
        print(f"  {bname}: " + " < ".join(f"{cid}({d:.3f})" for cid, d in rows))


if __name__ == "__main__":
    main()
