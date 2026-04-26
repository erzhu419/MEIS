"""Generate 4 missing intuition figures × 2 candidate prompts each
(mine + gpt-5.5's) via gpt-image-2. Output to paper_unified/figs_ab/
with names fig_X_{claude,gpt55}.png for user to pick.

Each figure targets a specific intuition/mechanism gap in the
unified paper:
  A: Minimum-embedding plane (2-axis geometric intuition)
  B: D vs BIC divergence mechanism (target-fit vs whole-model fit)
  C: LLM-gen kind-tier ladder (log-scale D across 4 tiers)
  D: Cross-family Peregrines replication bar (GPT vs Gemini MEIS effect)
"""

from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path
import urllib.request
import urllib.error

from _meis_keys import GPT_KEY, RUOLI_BASE_URL

IMG_URL = f"{RUOLI_BASE_URL}/images/generations"
CHAT_URL = f"{RUOLI_BASE_URL}/chat/completions"
IMG_MODEL = "gpt-image-2"
META_MODEL = "gpt-5.5"
OUT_DIR = Path(__file__).parent / "figs_ab"


# ---------------------------------------------------------------------------
# Figure specs: short description + my prompt. GPT-5.5's prompt will be
# generated at runtime for parity.
# ---------------------------------------------------------------------------

FIGURES = [
    {
        "name": "A_minimum_embedding_plane",
        "intent": (
            "Visualise the core 'minimum embedding' intuition as a 2D "
            "plane: x-axis is KL posterior drift, y-axis is structural "
            "cost lambda*|Delta_h|. Four hypothesis types sit at "
            "different locations: (a) in-vocab consistent at the origin "
            "(low on both), (b) orphan hypothesis near the y-axis "
            "(high structural, low KL), (c) in-vocab contradictory near "
            "the x-axis (low structural, high KL), (d) far point "
            "combining both failures. The D(h,B) = KL + lambda*|Delta| "
            "score is the Manhattan distance from origin, visualised as "
            "iso-D contour lines. Coherent hypotheses sit near origin; "
            "incoherent ones are pushed out along EITHER axis."
        ),
        "claude_prompt": (
            "Clean academic paper figure, minimal vector-graphics style, "
            "white background. A 2D scatter plot with axes: horizontal "
            "axis labeled 'KL drift on target latent: D_KL(P(theta*) || "
            "P(theta*|h))', vertical axis labeled 'structural cost: "
            "lambda * |Delta_h|'. Origin at bottom-left. Four labeled "
            "circular markers at specific positions: "
            "(1) green circle at origin labeled 'h_1 in-vocab consistent "
            "(low D, most coherent)'; "
            "(2) red circle at (x=0.1, y=2.0 high) labeled 'h_2 orphan "
            "(high structural cost, near-zero drift — Proposition 1)'; "
            "(3) orange circle at (x=3.0 high, y=0.1) labeled 'h_3 "
            "in-vocab contradictory (high drift, zero structural)'; "
            "(4) dark red circle at (x=2.5, y=2.0) labeled 'h_4 "
            "contradictory + orphan (highest D)'. "
            "Three dashed diagonal contour lines labeled 'D = 0.5', "
            "'D = 1.5', 'D = 3.0' curving from the y-axis to the x-axis "
            "as Manhattan-distance iso-contours. "
            "Title at top: 'D(h, B) = D_KL + lambda |Delta_h| as a "
            "2-axis minimum-embedding score'. "
            "Caption below: 'a hypothesis is coherent if and only if it "
            "is near the origin on BOTH axes'. "
            "NeurIPS publication quality, pure technical diagram, no "
            "photos."
        ),
        "size": "1024x1024",
    },
    {
        "name": "B_D_vs_BIC_divergence",
        "intent": (
            "Show the mechanism by which D and full-BIC disagree on "
            "qualitative benchmarks. Same candidate hypothesis in the "
            "middle. Two panels show how each metric scores it: D uses "
            "target-latent drift only, so orphan's auxiliary evidence "
            "doesn't count; BIC uses whole-model fit, which rewards the "
            "orphan's tightly-constrained auxiliary observations."
        ),
        "claude_prompt": (
            "Clean academic paper figure, two-panel horizontal layout, "
            "minimal vector-graphics style, white background. "
            "Shared input in the center: a rectangular box labeled "
            "'orphan hypothesis h: adds latent V with TIGHTLY-FIT "
            "auxiliary observation obs_V ~ Normal(V, 0.05). Disconnected "
            "from target theta*'. "
            "LEFT panel labeled 'D(h, B) view: target-specific KL + "
            "structural cost'. Below the label, a simple belief-network "
            "diagram with target latent theta* highlighted in blue, and "
            "the orphan V node floating outside a dashed region labeled "
            "'d-separated from theta*'. Arrow from V pointing to a box "
            "labeled 'KL drift on theta* = 0 (d-separated)'. Another "
            "box labeled 'structural penalty = lambda * 1 = 1.7'. "
            "D(h, B) = 1.7 shown in a rounded box. Red arrow label: "
            "'ORPHAN ranks LAST (correctly)'. "
            "RIGHT panel labeled 'full-BIC view: whole-model likelihood "
            "+ parameter penalty'. Below the label, the same belief "
            "network but with the target theta* NOT highlighted; "
            "instead, the auxiliary observation obs_V is highlighted "
            "with a bright yellow glow. Arrow labeled 'obs_V adds +big "
            "to log p(D|theta_MAP)'. Box labeled 'tight aux fit rewards "
            "the orphan: -2 log L drops more than k log N rises'. "
            "BIC result shown in rounded box: 'orphan ranked 2nd (NOT "
            "last)'. "
            "Bottom caption: 'empirical result on Noh + Eastern Han: "
            "tau(D, BIC) = 0.00 and 0.33 — D and BIC disagree where "
            "orphans add well-fitting auxiliary evidence'. "
            "NeurIPS publication quality."
        ),
        "size": "1024x1024",
    },
    {
        "name": "C_llmgen_kind_tier_ladder",
        "intent": (
            "Visualise the 212x/528x separation between LLM-declared "
            "coherence tiers (in-vocab vs orphan vs contradictory) on "
            "log-scale D. Shows that D autodiscovers 3 tiers without "
            "seeing the labels."
        ),
        "claude_prompt": (
            "Clean academic paper figure, horizontal log-scale number "
            "line, minimal vector-graphics style, white background. "
            "Horizontal axis logarithmically scaled from 10^-3 to 10^3, "
            "labeled 'D(h, B) [log scale]'. "
            "Eight circular markers placed at specific D values on the "
            "axis, colored by LLM-declared kind: "
            "GREEN (in-vocab): three dots at x=0.002, x=0.003, x=0.004 "
            "clustered tight near left edge, labeled 'in-vocab: "
            "density_bump, smaller_contact, taller'. "
            "BLUE (orphan): three dots at x=1.70, x=1.70, x=1.71 "
            "clustered tight in middle, labeled 'orphan: astro_luck, "
            "color_effect, birthmonth_spell'. "
            "RED (contradictory): two dots at x=918 and x=998, clustered "
            "tight near right edge, labeled 'contradictory: "
            "alice_shorter, reverse_footprint'. "
            "Two curly braces between clusters showing the log-gaps: "
            "'212x' between green and blue clusters; '528x' between "
            "blue and red clusters. "
            "Title at top: 'Ranking of 8 LLM-proposed hypotheses by D "
            "respects LLM-declared coherence tiers'. "
            "Caption: 'metric autodiscovers 3 coherence tiers from 8 "
            "LLM-generated hypotheses on Alice-Charlie, without seeing "
            "kind labels'. NeurIPS publication quality."
        ),
        "size": "1536x512",   # wide log-scale axis
    },
    {
        "name": "E_end_to_end_dataflow",
        "intent": (
            "End-to-end data flow through MEIS, complementary to the "
            "existing 4-layer architecture figure (which shows layer "
            "responsibilities but not actual data flow). Show what "
            "happens from a natural-language hypothesis statement "
            "input through to a coherence-ranked output, plus the "
            "side branch for cross-network transfer with a signature "
            "gate. Persistent belief store and cross-domain prior "
            "library shown as sidecar caches."
        ),
        "claude_prompt": (
            "Clean academic paper figure, vertical primary flow + a "
            "horizontal side branch, minimal vector-graphics style, "
            "white background. "
            "TOP: input box labeled 'natural-language hypothesis "
            "statement (e.g. \"Alice is denser than Charlie\")'. "
            "ARROW DOWN to a yellow rounded box: 'L4: LLM translator "
            "(GPT-5.5 / Gemini-3.x) emits strict-JSON Delta_h schema'. "
            "Two pale-grey sidecar boxes attached: 'cross-domain prior "
            "library (158 entries)' on the left; 'persistent BeliefStore "
            "(across-session posteriors)' on the right. "
            "ARROW DOWN to a gray rounded box: 'L1: PyMC build_model = "
            "B union Delta_h + observe E_h'. "
            "ARROW DOWN to a small box: 'NUTS sampler: 1000 draws x 2 "
            "chains'. "
            "ARROW DOWN to a green box: 'posterior over target latent "
            "theta*'. "
            "FROM the green box, two arrows fork to the right: "
            "(arm 1) 'KL drift on theta*: D_KL(P(theta*|D) || "
            "P(theta*|D, E_h))'  combined with  (arm 2) 'lambda * "
            "|Delta_h| from L3 structural cost'. The two arms join at "
            "a salmon-coloured rounded box: 'D(h, B) = KL + lambda |Delta|'. "
            "ARROW DOWN to a blue rounded box: 'rank candidates "
            "ascending; smallest D = most coherent'. "
            "ON the RIGHT side, a side branch labeled 'cross-network "
            "transfer': from the green posterior box, arrow points "
            "right to a small diamond labeled 'signature gate: "
            "sig(T) = sig(S)?'. YES branch goes to a salmon box "
            "'transfer source posterior log-SD to target prior'. "
            "NO branch goes to a red box 'raise ValueError'. "
            "Title at top: 'MEIS end-to-end pipeline: NL hypothesis -> "
            "coherence score (and signature-gated cross-network transfer)'. "
            "NeurIPS publication quality, pure technical diagram, no "
            "photos."
        ),
        "size": "1024x1024",
    },
    {
        "name": "D_crossfamily_peregrines",
        "intent": (
            "Show the cross-family replication: Gemini-3-flash replicates "
            "GPT's 'LLM doesn't know Poisson without MEIS' finding on "
            "the count_or_poisson regex tier."
        ),
        "claude_prompt": (
            "Clean academic paper figure, horizontal layout, minimal "
            "vector-graphics style, white background. Two side-by-side "
            "stacked bar charts. "
            "LEFT chart titled 'GPT-5.4 scientist (original P2.1, n=32)'. "
            "X-axis two categories: 'baseline' and 'MEIS-full'. "
            "Bar for baseline at 0% (essentially empty); bar for "
            "MEIS-full at 56% (filled in green up to 56%). "
            "Label above MEIS bar: 'p < 0.001'. "
            "RIGHT chart titled 'Gemini-3-flash scientist (replication, "
            "n=6)'. Same X-axis. Baseline bar at 0% (empty); MEIS bar "
            "at 67% (filled in green up to 67%). Label above MEIS bar: "
            "'p = 0.012'. "
            "Shared y-axis labeled 'fraction of seeds mentioning "
            "Poisson / log-rate / lambda (count_or_poisson regex tier)'. "
            "Title at top: 'Cross-family replication of the P2.1 "
            "headline finding'. "
            "Caption below: 'both families: zero baseline scientists "
            "mention Poisson; MEIS priming consistently elicits it. "
            "The effect is NOT GPT-specific.' "
            "NeurIPS publication quality, pure technical diagram."
        ),
        "size": "1536x1024",
    },
]


# ---------------------------------------------------------------------------
# Ask gpt-5.5 to generate its own prompt for each figure
# ---------------------------------------------------------------------------


META_PROMPT_TEMPLATE = """\
You are a top-notch academic-figure prompt engineer. For the figure
described below, write a SINGLE image-generation prompt for
gpt-image-2 that would render a clean, technical, NeurIPS-style
figure capturing the intuition described. The figure should be pure
vector-style diagram (not photorealistic, no human figures, no
photos). Focus on clarity of the intuition, not on being flashy.
Use labeled boxes, arrows, axes, or ladders as appropriate.
Be specific about colours, positions, labels, and the caption.
Keep the prompt 250-400 words so it's richly specified but not
bloated.

Figure intent:
{intent}

Respond with JUST the prompt text, no preamble or JSON wrapper.
"""


def call_chat(prompt: str) -> str:
    payload = {
        "model": META_MODEL,
        "messages": [
            {"role": "system",
             "content": "You write concise, information-dense technical-figure prompts for gpt-image-2."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.4,
    }
    req = urllib.request.Request(
        CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {GPT_KEY}",
                 "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"].strip()


def generate_one(prompt_text: str, size: str, out_path: Path) -> bool:
    payload = {
        "model": IMG_MODEL,
        "prompt": prompt_text,
        "size": size,
        "n": 1,
    }
    req = urllib.request.Request(
        IMG_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {GPT_KEY}",
                 "Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            item = body["data"][0]
            if item.get("b64_json"):
                out_path.write_bytes(base64.b64decode(item["b64_json"]))
            elif item.get("url"):
                with urllib.request.urlopen(item["url"], timeout=120) as im:
                    out_path.write_bytes(im.read())
            return True
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="replace")
            if "usage_limit" in err or "cooldown" in err:
                if attempt < 2:
                    print(f"    (retry {attempt+1} after 30s: {err[:80]})",
                          flush=True)
                    time.sleep(30)
                    continue
            print(f"    HTTP {e.code}: {err[:120]}", flush=True)
            return False
        except Exception as e:
            if attempt < 2:
                time.sleep(10)
                continue
            print(f"    ERR: {e}", flush=True)
            return False
    return False


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Force size to 1024x1024 since earlier experiments showed 1536x
    # sometimes rate-limits
    cache_path = OUT_DIR / "_prompts.json"
    cached = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    for fig in FIGURES:
        name = fig["name"]
        intent = fig["intent"]
        size = "1024x1024"   # fallback to supported size
        claude_prompt = fig["claude_prompt"]
        gpt_prompt = cached.get(name, {}).get("gpt_prompt")
        if not gpt_prompt:
            print(f"  asking gpt-5.5 to write prompt for {name}...",
                  flush=True)
            try:
                gpt_prompt = call_chat(
                    META_PROMPT_TEMPLATE.format(intent=intent))
            except Exception as e:
                print(f"    META FAILED: {e}", flush=True)
                continue
            cached[name] = dict(claude_prompt=claude_prompt,
                                  gpt_prompt=gpt_prompt, intent=intent)
            cache_path.write_text(json.dumps(cached, indent=2))

        # Render both variants
        for variant, text in [("claude", claude_prompt),
                                ("gpt55", gpt_prompt)]:
            out_path = OUT_DIR / f"{name}__{variant}.png"
            if out_path.exists():
                print(f"  (cached)  {out_path.name}", flush=True)
                continue
            print(f"  rendering {out_path.name} ({size})...", flush=True)
            ok = generate_one(text, size, out_path)
            if ok:
                print(f"    done ({out_path.stat().st_size/1024:.0f} KB)",
                      flush=True)
            time.sleep(8)   # pacing for rate limits

    print("\nDone. Images in:", OUT_DIR)


if __name__ == "__main__":
    main()
