"""Deterministic answer and remote-page metrics for the frozen Qwen harness."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
import re
from statistics import fmean, pstdev
import string


def _mean(values):
    values = list(values)
    return fmean(values) if values else 0.0


def _late(layers):
    return (pages for layer, pages in layers.items() if 20 <= int(layer) <= 27)


def _union(pages):
    """Accept either GenerationResult.selected_pages_union or its late-layer union."""
    if isinstance(pages, Mapping):
        return set().union(*_late(pages))
    return set(pages)


def score_r6_item(text, token_ids, gold_answer, stale_answer, late_layer_pages,
                  gold_page, stale_page) -> dict:
    """Score the first code and the fraction of late layers with a matching head."""
    # Decode once in the engine. Token IDs have no tokenizer-independent digit values.
    match = re.search(r"(?<![0-9])([0-9]{4})(?![0-9])", text)
    code = match.group(1) if match else None
    selected = [set().union(*heads) for heads in _late(late_layer_pages)]
    return dict(
        exact_4digit=code is not None and code == gold_answer,
        stale_copy=code is not None and code == stale_answer,
        gold_page_recall_late=_mean(gold_page in pages for pages in selected),
        stale_page_rate_late=_mean(stale_page in pages for pages in selected),
    )


def aggregate_r6(records: Iterable[dict]) -> dict:
    """Reduce one live prediction per (pair_id, world), with its control alongside."""
    rows = list(records)
    pairs = {}
    for row in rows:
        pair = pairs.setdefault(row["pair_id"], {})
        world = row["world"]
        if world not in (0, 1) or world in pair:
            raise ValueError("expected exactly one reaffirm and one revision per pair")
        pair[world] = row
    if any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("incomplete R6 pair")

    def paired(key):
        return _mean(all(row[key] for row in pair.values()) for pair in pairs.values())

    result = dict(
        paired_both_worlds_exact=paired("exact_4digit"),
        reaffirm_exact=_mean(pair[0]["exact_4digit"] for pair in pairs.values()),
        revise_exact=_mean(pair[1]["exact_4digit"] for pair in pairs.values()),
        mean_exact=_mean(row["exact_4digit"] for row in rows),
        stale_copy_rate=_mean(row["stale_copy"] for row in rows),
        unrelated_exact=_mean(row["unrelated_exact"] for row in rows),
        gold_page_recall_late=_mean(row["gold_page_recall_late"] for row in rows),
        stale_page_rate_late=_mean(row["stale_page_rate_late"] for row in rows),
        mean_j_rt=_mean(row["j_rt"] for row in rows),
        mean_decode_ms_per_tok=_mean(row["decode_ms_per_tok"] for row in rows),
        max_peak_vram_mb=max((max(row["peak_vram_mb"], row.get("unrelated", {}).get("peak_vram_mb", 0.))
                              for row in rows), default=0.0),
    )
    if rows and "meis_route_correct" in rows[0]:
        result["meis_route_paired_acc"] = paired("meis_route_correct")
    return result


_PUNCTUATION = str.maketrans("", "", string.punctuation)


def _normalize(text):
    words = re.sub(r"\b(a|an|the)\b", " ", str(text).lower().translate(_PUNCTUATION))
    return " ".join(words.split())


def _reference_variants(gold_answer) -> list[str]:
    raw = str(gold_answer).strip()
    variants = [raw]
    m = re.match(r"^(.*?)\s*\((?:or\s+)?([^()]+)\)\s*\.?$", raw, flags=re.IGNORECASE)
    if m:
        variants.extend([m.group(1).strip(), m.group(2).strip()])
    out = []
    for v in variants:
        norm = _normalize(v)
        if norm and norm not in out:
            out.append(norm)
    return out or [""]


_NUM_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20",
}


def _normalize_nums(text: str) -> str:
    return " ".join(_NUM_WORDS.get(tok, tok) for tok in text.split())


def score_longmemeval_item(text, gold_answer, late_layer_union_pages,
                           latest_evidence_pages, earlier_evidence_pages) -> dict:
    """Latest evidence is a hit indicator. All-evidence recall counts covered pages."""
    prediction = _normalize(text)
    pred_num = _normalize_nums(prediction)
    predicted = prediction.split()
    variants = _reference_variants(gold_answer)
    best_substr = any(ans and ans in prediction for ans in variants)
    best_substr_num = any(
        ans and (_normalize_nums(ans) in pred_num.split() if len(ans.split()) == 1 and _normalize_nums(ans).isdigit()
                 else _normalize_nums(ans) in pred_num)
        for ans in variants
    )
    best_f1 = best_rec = 0.0
    for ans in variants:
        gold = ans.split()
        overlap = sum((Counter(predicted) & Counter(gold)).values())
        best_f1 = max(best_f1, 2 * overlap / max(1, len(predicted) + len(gold)))
        best_rec = max(best_rec, overlap / max(1, len(gold)))
    pages = _union(late_layer_union_pages)
    latest = bool(pages & latest_evidence_pages)
    evidence = latest_evidence_pages | earlier_evidence_pages
    return dict(
        ans_substr=best_substr,
        ans_substr_num=best_substr_num,
        token_f1=best_f1,
        token_recall=best_rec,
        latest_evidence_recall=latest,
        all_evidence_recall=len(pages & evidence) / max(1, len(evidence)),
        stale_only_hit=not latest and bool(pages & earlier_evidence_pages),
    )


def score_nolima_item(text, gold_answers, late_layer_union_pages, gold_needle_pages) -> dict:
    """Adobe's literal substring test plus case-insensitive containment and EM."""
    folded = text.casefold()
    return dict(
        contains_ci=any(answer.casefold() in folded for answer in gold_answers),
        contains_cs=any(answer in text for answer in gold_answers),
        em_ci=any(answer.casefold() == folded.strip() for answer in gold_answers),
        gold_needle_page_recall=bool(_union(late_layer_union_pages) & gold_needle_pages),
    )


def aggregate_records(records: Iterable[dict], keys: Iterable[str]) -> dict[str, float]:
    """Keep metric names for means and add a _std suffix for population deviations."""
    rows = list(records)
    result = {}
    for key in keys:
        values = [float(row[key]) for row in rows]
        result[key] = _mean(values)
        result[key + "_std"] = pstdev(values) if values else 0.0
    return result
