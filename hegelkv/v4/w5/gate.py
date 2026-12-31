"""Lexical routing heuristics on public query words and sparse page hits."""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
import inspect
import math
import re
from time import perf_counter

from hegelkv.v4.w4.postings import _is_content_term


@dataclass(frozen=True)
class GateDecision:
    strong: bool
    empty: bool
    c1: int
    p_value: float
    real_max: float
    top_page: int | None
    n_ties_at_max: int
    shifted_maxima: tuple[float, ...]
    n_trials: int
    gate_ms: float = field(compare=False)
    mode: str
    supported_words: tuple[str, ...]


def _query_words(query_ids, tokenizer) -> dict[str, set[int]]:
    """Reassemble decoded pieces before deciding whether a word is content."""
    if tokenizer is None:
        return {str(int(t)): {int(t)} for t in query_ids}

    pieces = []
    owners = []
    for token in map(int, query_ids):
        text = tokenizer.decode([token])
        if text.strip().startswith("<") and text.strip().endswith(">"):
            text = " "
        # Keep the surface for word reconstruction, but only give A3 credit
        # to fragments that would pass its own token-level content test.
        pieces.append(text)
        owner = token if _is_content_term(text) else None
        owners.extend(owner if char.isalnum() else None for char in text)

    # Split on word boundaries only after reassembly. Internal apostrophes
    # and hyphens join fragments but punctuation alone earns no BM25 credit.
    words: dict[str, set[int]] = {}
    for match in re.finditer(r"[^\W_]+(?:['’\-][^\W_]+)*", "".join(pieces)):
        word = match.group().casefold()
        if _is_content_term(word):
            tokens = owners[match.start():match.end()]
            words.setdefault(word, set()).update(t for t in tokens if t is not None)
    return words


def _positive_hits(
    contributions: Mapping[str, Mapping[int, float]], eligible: Collection[int] | None,
) -> dict[str, dict[int, float]]:
    hits = {}
    for word in sorted(contributions):
        row = {p: float(v) for p, v in contributions[word].items()
               if v > 0 and (eligible is None or p in eligible)}
        if row:
            hits[word] = row
    return hits


def extract_word_page_contributions(
    store, query_ids: Sequence[int], eligible_pages: Sequence[int], *,
    tokenizer=None, k1: float = 1.2, b: float = 0.75,
) -> tuple[dict[str, dict[int, float]], dict[str, int]]:
    """Return eligible positive BM25 hits and archive-wide document frequencies."""
    eligible = eligible_pages if isinstance(eligible_pages, range) else set(map(int, eligible_pages))
    native = getattr(store, "term_page_contributions", None)
    if callable(native):
        options = dict(eligible_pages=eligible_pages, tokenizer=tokenizer, k1=k1, b=b)
        params = inspect.signature(native).parameters
        if "content_only" in params:
            options["content_only"] = True
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            options = {k: v for k, v in options.items() if k in params}
        contributions, dfs = native(query_ids, **options)
        hits = _positive_hits(contributions, eligible)
        return hits, {word: dfs[word] for word in hits}

    if not math.isfinite(k1) or k1 < 0 or not 0 <= b <= 1:
        raise ValueError("BM25 requires finite k1 >= 0 and b in [0, 1]")
    hits, dfs = {}, {}
    seen = set()
    for word, tokens in _query_words(query_ids, tokenizer).items():
        # A3 credits each query token once. A shared suffix alone must never
        # masquerade as co-location of two words. Credit its first occurrence.
        tokens = tokens - seen
        seen.update(tokens)
        if not tokens:
            continue
        # Fragments may hit the same physical page. Count the union for S7,
        # retaining the original token-specific IDF for A3 scoring.
        pages = set() if len(tokens) > 1 else None
        row = {}
        for token in sorted(tokens):
            df = store.df.get(token, 0)
            if not df:
                continue
            idf = math.log1p((store.num_pages - df + 0.5) / (df + 0.5))
            start, stop = store.offsets[token]
            for i in range(start, stop):
                page = store.posting_pages[i]
                if pages is not None:
                    pages.add(page)
                if page not in eligible:
                    continue
                tf = store.posting_tfs[i]
                norm = k1 * (1 - b + b * store._page_lengths[page] / store.avg_page_len)
                score = idf * tf * (k1 + 1) / (tf + norm)
                if score > 0:
                    row[page] = row.get(page, 0.0) + score
        if row:
            hits[word] = row
            dfs[word] = len(pages) if pages is not None else df
    return hits, dfs


def _top_support(hits):
    totals = {}
    for row in hits.values():
        for page, value in row.items():
            totals[page] = totals.get(page, 0.0) + value
    top = max(totals, key=lambda p: (totals[p], -p), default=None)
    peak = totals.get(top, 0.0)
    ties = sum(value == peak for value in totals.values())
    supported = tuple(word for word, row in hits.items() if top in row)
    return peak, top, ties, supported


def colocation_gate(
    word_contribs: Mapping[str, Mapping[int, float]], eligible_pages: Sequence[int], *,
    seed: int = 601, n_trials: int = 31,
) -> GateDecision:
    """Cyclically shift each word's sparse histogram on the eligible page order."""
    start = perf_counter()
    if n_trials < 0:
        raise ValueError("n_trials must be non-negative")
    # Contiguous archives can be enormous. A range already encodes the sorted
    # unique IDs and supports constant-time membership and index lookup.
    if isinstance(eligible_pages, range):
        eligible = eligible_pages if eligible_pages.step > 0 else eligible_pages[::-1]
        position = eligible.index
    else:
        eligible = {p: i for i, p in enumerate(sorted(set(map(int, eligible_pages))))}
        position = eligible.__getitem__
    size = len(eligible)
    hits = _positive_hits(word_contribs, eligible)
    peak, top, ties, supported = _top_support(hits)
    maxima = []
    if hits:
        sparse = {w: [(position(p), v) for p, v in row.items()] for w, row in hits.items()}
        for trial in range(1, n_trials + 1):
            shifted = {}
            for word, row in sparse.items():
                digest = sha256(f"{seed}|{word}|{trial}".encode()).digest()
                offset = int.from_bytes(digest, "big") % size
                for pos, value in row:
                    page = (pos + offset) % size
                    shifted[page] = shifted.get(page, 0.0) + value
            maxima.append(max(shifted.values(), default=0.0))
    p_value = (1 + sum(m >= peak - 1e-12 for m in maxima)) / (n_trials + 1) if hits else 1.0
    return GateDecision(
        strong=len(supported) >= 2 and p_value <= 2.0 / (n_trials + 1),
        empty=not hits, c1=len(supported), p_value=p_value, real_max=peak,
        top_page=top, n_ties_at_max=ties, shifted_maxima=tuple(maxima), n_trials=n_trials,
        gate_ms=(perf_counter() - start) * 1000, mode="colocation", supported_words=supported,
    )


def max_idf_gate(
    word_dfs: Mapping[str, int], num_pages: int, *,
    word_contribs: Mapping[str, Mapping[int, float]] | None = None, threshold: float = 0.01,
) -> GateDecision:
    """S7 tests every positively matched word, including those off the top page.

    With DF alone, positive DFs denote matches and page diagnostics stay empty.
    """
    start = perf_counter()
    if word_contribs is None:
        matched = {word for word, df in word_dfs.items() if df > 0}
        peak, top, ties, supported = 0.0, None, 0, ()
    else:
        hits = _positive_hits(word_contribs, None)
        matched = hits.keys()
        peak, top, ties, supported = _top_support(hits)
    strong = any(0 < word_dfs.get(w, 0) / max(1, num_pages) <= threshold for w in matched)
    return GateDecision(
        strong=strong, empty=not matched, c1=len(supported), p_value=0.0 if strong else 1.0,
        real_max=peak, top_page=top, n_ties_at_max=ties, shifted_maxima=(), n_trials=0,
        gate_ms=(perf_counter() - start) * 1000, mode="max_idf", supported_words=supported,
    )
