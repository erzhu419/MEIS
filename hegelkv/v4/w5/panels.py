"""Wave 5 evaluation panels. Retrieval inputs never carry BRIGHT annotations."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Sequence

from hegelkv.sota_bench import datasets
from hegelkv.v4.w4 import contracts as w4
from hegelkv.v4.w4.contracts import W4NoLiMaItem


_PLACEMENT_SPLIT = "placement_replication_w5"


def _inventory(nolima_dir, tokenizer, seq_len):
    root = Path(nolima_dir)
    if not (root / "haystack").is_dir() and (root / "data" / "haystack").is_dir():
        root = root / "data"
    path = root / "needle_set.json"
    if not path.is_file():
        path = root / "needlesets" / path.name
    cases = datasets._nolima_cases(json.loads(path.read_text(encoding="utf-8")))
    variants = {(exp, row[0], row[1]): row for exp, rows in cases.items() for row in rows}
    if not variants:
        raise ValueError("No NoLiMa variants")
    return cases, variants, datasets._read_books(root, tokenizer, seq_len)


def _archived_placements(cases, variants, books, exclude_seeds):
    # Each fresh draw saw only its own dev replay and W3. Pooling the seeds
    # before replaying fresh_confirm would change the archived draws.
    fresh_seeds = (42, 511)
    dev = {s: w4._dev_placements(cases, books, s)
           for s in set(exclude_seeds).union(fresh_seeds, {w4._W3_NOLIMA_SEED})}
    excluded = set().union(*(dev[s] for s in exclude_seeds))
    for s in fresh_seeds:
        reference = dev[w4._W3_NOLIMA_SEED] | dev[s]
        excluded.update(w4._fresh_placements(variants, books, reference, 100, random.Random(s)))
    return excluded


def _inversion(exp):
    return "Inv" if exp.endswith("Inv") else "non-Inv"


def _balanced_placements(variants, books, excluded, n, rng, *, depths=w4._DEPTHS, preferred=()):
    """Draw without replacement, keeping running marginal counts."""
    family, inversion, experiment = Counter(), Counter(), Counter()
    depth_count, book_count, pairs, bands = Counter(), Counter(), Counter(), Counter()
    selected = []

    def priority(cell):
        exp, book, depth = cell
        # Each fifth of the book contains one original depth. On the finer
        # grid fill underrepresented fifths before breaking ties by exact depth.
        return (family[exp.removesuffix("Inv")], experiment[exp], inversion[_inversion(exp)],
                bands[int(5 * depth)] + book_count[book], depth_count[depth], pairs[book, depth])

    def draw(grid, *, filling=False):
        first = len(selected)
        cells = defaultdict(list)
        for key in variants:
            for book in books:
                for depth in grid:
                    placement = (*key, book, depth)
                    if placement not in excluded:
                        cells[key[0], book, depth].append(placement)
        available = list(cells)
        rng.shuffle(available)
        for rows in cells.values():
            rng.shuffle(rows)
            if preferred:
                rows.sort(key=lambda p: p[:3] in preferred)
        while available and len(selected) < n:
            cell = min(available, key=priority)
            exp, book, depth = cell
            selected.append(cells[cell].pop())
            if not cells[cell]:
                available.remove(cell)
            family[exp.removesuffix("Inv")] += 1
            inversion[_inversion(exp)] += 1
            experiment[exp] += 1
            book_count[book] += 1
            depth_count[depth] += 1
            bands[int(5 * depth)] += 1
            pairs[book, depth] += 1

        # A depleted cell can force a late imbalance. Exchange only within
        # the same experiment and hold the other coordinate fixed.
        for axis, counts, values in ((3, book_count, books), (4, depth_count, grid)):
            for i in reversed(range(first, len(selected))):
                old = selected[i]
                for value in sorted(values, key=counts.__getitem__):
                    if counts[old[axis]] <= counts[value] + 1:
                        break
                    if filling and axis == 4 and int(5 * old[4]) != int(5 * value):
                        continue
                    book, depth = (value, old[4]) if axis == 3 else (old[3], value)
                    if cells[old[0], book, depth]:
                        selected[i] = cells[old[0], book, depth].pop()
                        cells[old[0], old[3], old[4]].append(old)
                        counts[old[axis]] -= 1
                        counts[value] += 1
                        break

    # Double the archived midpoint denominator. Odd numerators at this
    # resolution cannot coincide with either W4 grid, even on tiny corpora.
    size = len(variants) * len(books)
    steps = 20 * (1 + 100 // (10 * size))
    while steps * size < n:
        steps *= 2
    draw(depths)
    finer = len(selected) < n
    if finer:
        draw([(i + 0.5) / steps for i in range(steps)], filling=True)
    return selected, finer


def _crossover_order(exp_ids, n):
    if not 0 <= n <= len(exp_ids):
        raise ValueError("Crossover size must be within the panel")
    groups = defaultdict(list)
    for i in reversed(range(len(exp_ids))):
        groups[exp_ids[i]].append(i)
    family, experiment, inversion = Counter(), Counter(), Counter()
    result = []
    for _ in range(n):
        exp = min(groups, key=lambda e: (
            family[e.removesuffix("Inv")], experiment[e], inversion[_inversion(e)], groups[e][-1],
        ))
        result.append(groups[exp].pop())
        if not groups[exp]:
            del groups[exp]
        family[exp.removesuffix("Inv")] += 1
        experiment[exp] += 1
        inversion[_inversion(exp)] += 1
    return result


def load_nolima_w5_placement_panel(
    nolima_dir, tokenizer, *, seq_len=16384, n_items=200, seed=611, page_size=64,
    prompt_mode="chat", exclude_seeds=(1, 42, 511),
) -> tuple[list[W4NoLiMaItem], dict[str, Any]]:
    if seq_len <= 256 or n_items < 0 or page_size <= 0 or prompt_mode not in ("chat", "raw"):
        raise ValueError("Invalid NoLiMa panel settings")
    cases, variants, books = _inventory(nolima_dir, tokenizer, seq_len)
    exclude_seeds = list(exclude_seeds)
    excluded = _archived_placements(cases, variants, books, exclude_seeds)
    rng = random.Random(seed)
    placements, finer = _balanced_placements(variants, books, excluded, n_items, rng)
    # Interleave coarse and fallback placements so the first 100 are paired
    # even when a stratum was exhausted on the archived grid.
    if finer:
        order = _crossover_order([p[0] for p in placements], n_items)
        placements = [placements[i] for i in order]
    overlap = sorted(excluded.intersection(placements))
    assert not overlap and len(set(placements)) == n_items
    items = []
    for p in placements:
        item = w4._render_nolima(p, variants[p[:3]], books, tokenizer, seq_len,
                                 page_size, prompt_mode, rng)
        items.append(W4NoLiMaItem(**vars(item), split_kind=_PLACEMENT_SPLIT))
    return items, {
        "split_kind": _PLACEMENT_SPLIT, "seed": seed, "exclude_seeds": exclude_seeds,
        "excluded_count": len(excluded), "overlapping_placements": overlap,
        "family_counts": dict(Counter(p[0].removesuffix("Inv") for p in placements)),
        "inversion_counts": dict(Counter(_inversion(p[0]) for p in placements)),
        "book_counts": dict(Counter(p[3] for p in placements)),
        "depth_counts": dict(Counter(p[4] for p in placements)),
        "used_finer_depth_grid": finer,
    }


def select_balanced_crossover_subset(items: Sequence[W4NoLiMaItem], n: int = 100) -> list[int]:
    """Choose the earliest balanced sample and retain its panel order."""
    return sorted(_crossover_order([item.exp_id for item in items], n))


def remap_pages_by_source_span(
    source_prefix_len: int, target_prefix_len: int, page_ids: Sequence[int], *, page_size: int = 64,
) -> list[int]:
    """Proportional approximation when only token counts are available."""
    if min(source_prefix_len, target_prefix_len) < 0 or page_size <= 0:
        raise ValueError("Invalid prefix length or page size")
    result = set()
    for p in page_ids:
        start = p * page_size
        if not 0 <= start < source_prefix_len:
            raise ValueError("Page outside source prefix")
        stop = min(start + page_size, source_prefix_len)
        scale = source_prefix_len * page_size
        result.update(range(start * target_prefix_len // scale,
                            (stop * target_prefix_len + scale - 1) // scale))
    return sorted(result)


def remap_pages_exact_spans(
    source_offsets: Sequence[tuple[int, int]], target_offsets: Sequence[tuple[int, int]],
    page_ids: Sequence[int], page_size: int = 64,
) -> list[int]:
    """Map overlap in common half-open text coordinates, ignoring empty tokens."""
    if page_size <= 0:
        raise ValueError("Invalid page size")
    spans = []
    for page in sorted(set(page_ids)):
        start = page * page_size
        if not 0 <= start < len(source_offsets):
            raise ValueError("Page outside source prefix")
        for lo, hi in source_offsets[start:start + page_size]:
            if lo >= hi:
                continue
            if spans and lo <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(hi, spans[-1][1]))
            else:
                spans.append((lo, hi))
    ends = [hi for _, hi in spans]
    result = set()
    for i, (lo, hi) in enumerate(target_offsets):
        j = bisect_right(ends, lo)
        if lo < hi and j < len(spans) and spans[j][0] < hi:
            result.add(i // page_size)
    return sorted(result)


@dataclass(frozen=True)
class HaloProbeCase:
    case_id: str
    base_index: int
    seq_len: int
    alignment: str
    exp_id: str
    test_id: str
    book_idx: int
    normalized_depth: float
    item: W4NoLiMaItem
    needle_pages: tuple[int, ...]
    local_context_hash: str


def _halo_prompt(variant, tokenizer, prompt_mode, rng):
    """Freeze W4 prompt components before cutting the book in token space."""
    _, _, needle, query, template, gold, chars = variant
    if "{CHAR}" in needle:
        if not chars:
            raise ValueError("Missing NoLiMa character_set")
        name = str(rng.choice(chars))
        needle, query = needle.replace("{CHAR}", name), query.replace("{CHAR}", name)
        gold = [name]
    if not needle or not gold:
        raise ValueError("Missing NoLiMa needle or gold answers")
    header, suffix = template.split("{haystack}")
    question = suffix.replace("{question}", query)
    if prompt_mode == "chat":
        header = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                  "<|im_start|>user\n" + header)
        question += "<|im_end|>\n<|im_start|>assistant\n"
    else:
        question += "\nAnswer:"
    insertion, (span,) = datasets._encode_spans(
        tokenizer, " " + needle + "\n", [(1, 1 + len(needle))],
    )
    return (datasets._encode(tokenizer, header), insertion, span,
            datasets._encode(tokenizer, question), list(map(str, gold)))


def _halo_probes(index, placement, prompt, book, lengths, page_size, local_pad):
    exp, kind, test, book_idx, depth = placement
    header, insertion, (lo, hi), question, gold = prompt
    ids, lines = book
    width = hi - lo
    offsets = {"centered": (page_size - width) // 2, "split": page_size - width // 2}
    # Keep a single source cut. The two alignment arms can differ by half
    # a page, so first reserve enough book text on both sides of that cut.
    windows = {}
    for alignment, offset in offsets.items():
        for length in lengths:
            start = round((depth * length - offset) / page_size) * page_size + offset
            left = start - lo - len(header)
            right = length - len(header) - left - len(insertion)
            if min(left, right) < local_pad or abs(start / length - depth) >= 0.01:
                raise ValueError("Cannot place a padded needle at the requested depth")
            windows[alignment, length] = (left, right)
    min_cut = max(left for left, _ in windows.values())
    max_cut = len(ids) - max(right for _, right in windows.values())
    line = bisect_left(lines, min_cut - 1)
    cut = lines[line] + 1 if line < len(lines) and lines[line] < max_cut else min_cut

    for alignment in offsets:
        # Very short templates and a book exactly as long as the prefix
        # may require separate cuts for the two arms, never for the lengths.
        left_max, right_max = windows[alignment, lengths[-1]]
        anchor = min(max(cut, left_max), len(ids) - right_max)
        reference = None
        previous = None
        for length in lengths:
            left, right = windows[alignment, length]
            if previous is not None:
                added = (left - previous[0], right - previous[1])
                if any(delta <= 0 or delta % page_size for delta in added):
                    raise ValueError("Halo extension must add whole pages on both sides")
            previous = (left, right)
            prefix = header + ids[anchor-left:anchor] + insertion + ids[anchor:anchor+right]
            start = len(header) + left + lo
            stop = start + width
            pages = tuple(sorted(datasets._pages([(start, stop)], page_size)))
            assert len(prefix) == length and start % page_size == offsets[alignment]
            if alignment == "centered":
                assert len(pages) == 1 and start % page_size and stop % page_size
            else:
                assert len(pages) == 2 and pages[1] == pages[0] + 1
            context = prefix[start-local_pad:stop+local_pad]
            if reference is None:
                reference = context
            elif context != reference:
                raise AssertionError("Halo length pair has mismatched local tokens")
            digest = hashlib.sha256(json.dumps(context, separators=(",", ":")).encode()).hexdigest()
            item = W4NoLiMaItem(
                exp, kind, test, book_idx, depth, prefix, question, gold,
                (start, stop), set(pages), "halo_falsifier_w5",
            )
            yield HaloProbeCase(
                f"halo-{index:03d}-{alignment}-{length}", index, length, alignment, exp,
                test, book_idx, depth, item, pages, digest,
            )


def load_halo_falsifier_panel(
    nolima_dir, tokenizer, *, n_cases=100, seed=611, page_size=64, prompt_mode="chat",
    local_pad=96, lengths=(16384, 65536),
) -> tuple[list[HaloProbeCase], dict[str, Any]]:
    """Make nested token windows. Skipped counts refer to distinct variants."""
    lengths = tuple(sorted(lengths))
    if (n_cases < 0 or page_size < 6 or prompt_mode not in ("chat", "raw") or local_pad < 0
            or not lengths or len(set(lengths)) != len(lengths)
            or any(length <= 0 or length % page_size for length in lengths)):
        raise ValueError("Invalid halo panel settings")
    _, variants, books = _inventory(nolima_dir, tokenizer, lengths[-1])
    rng = random.Random(seed)
    prompts, preferred = {}, set()
    too_long = too_short = 0
    for key, variant in variants.items():
        prompt = _halo_prompt(variant, tokenizer, prompt_mode, rng)
        lo, hi = prompt[2]
        if hi - lo > page_size - 4:
            too_long += 1
        elif hi - lo < 2:
            too_short += 1
        else:
            prompts[key] = prompt
            if hi - lo <= 3 * page_size // 4:
                preferred.add(key)  # Leave at least an eighth of a page on each side.
    if not prompts:
        raise ValueError("No needles can be both centered and split")
    # With few eligible needles, add interior locations only. The placement
    # panel's extreme midpoint depths may leave no room for the local window.
    size = len(prompts) * len(books)
    steps = (n_cases + size - 1) // size
    depths = w4._DEPTHS
    if steps > len(depths):
        depths = tuple(0.1 + 0.8 * i / (steps - 1) for i in range(steps))
    base, _ = _balanced_placements(prompts, books, set(), n_cases, rng,
                                   depths=depths, preferred=preferred)
    probes = []
    for index, p in enumerate(base):
        probes.extend(_halo_probes(
            index, p, prompts[p[:3]], books[p[3]], lengths, page_size, local_pad,
        ))
    return probes, {
        "n_cases": n_cases, "lengths": list(lengths), "total_probes": len(probes),
        "local_context_match_verified": True, "skipped_too_long": too_long,
        "skipped_too_short": too_short, "seed": seed, "local_pad": local_pad,
    }


KU_W5_POLICIES = (
    "fixed_pack", "oldest_first", "newest_complete_chronological", "full_authorized_history",
)


def _length_quantiles(items):
    lengths = sorted(len(item.prefix_ids) for item in items)

    def percentile(p):
        if not lengths:
            return None
        i, remainder = divmod((len(lengths) - 1) * p, 100)
        if not remainder:
            return lengths[i]
        return (lengths[i] * (100 - remainder) + lengths[i + 1] * remainder) / 100

    return {key: percentile(p) for key, p in (("min", 0), ("p50", 50), ("p90", 90), ("max", 100))}


def load_ku_w5_panel(
    data_path, tokenizer, *, seq_len, policy, max_items=None, page_size=64, prompt_mode="chat",
) -> tuple[list[Any], dict[str, Any]]:
    """Report realized prefix lengths and the effective W4 prefix limit."""
    if policy not in KU_W5_POLICIES:
        raise ValueError(f"Unknown KU packing policy: {policy}")
    if (seq_len <= 0 or page_size <= 0 or prompt_mode not in ("raw", "chat")
            or (max_items is not None and max_items < 0)):
        raise ValueError("Invalid KU panel settings")
    cap = {
        "fixed_pack": seq_len,
        "oldest_first": seq_len - 128 if seq_len == 32768 else seq_len,
        "newest_complete_chronological": max(0, seq_len - 128),
        "full_authorized_history": None,
    }[policy]
    kwargs = dict(seq_len=seq_len, max_items=max_items, page_size=page_size,
                  prompt_mode=prompt_mode)
    counts = {"complete": 0, "partial": 0, "absent": 0}
    skipped = []
    if max_items == 0:
        items = []
    elif policy == "fixed_pack":
        items = w4.load_ku_fixed_pack_items(data_path, tokenizer, skipped=skipped, **kwargs)
        # Fixed packing retains each present evidence session in full. A
        # referenced session missing from the source still counts against it.
        missing = {
            str(row["question_id"])
            for row in json.loads(Path(data_path).read_text(encoding="utf-8"))
            if row["question_type"] == "knowledge-update"
            and set(row.get("answer_session_ids") or ()).difference(row["haystack_session_ids"])
        }
        for item in items:
            cohort = "partial" if item.question_id in missing else "complete"
            counts[cohort if item.evidence_spans else "absent"] += 1
    else:
        items = w4.load_ku_w4_items(data_path, tokenizer, policy=policy, **kwargs)
        for item in items:
            counts[item.evidence_cohort] += 1
    return items, {
        "policy": policy, "seq_len": seq_len, "hard_cap": cap, "n_items": len(items),
        "length_quantiles": _length_quantiles(items), "cohort_counts": counts,
        "skipped_ids": skipped,
    }


BRIGHT_REPO = "xlangai/BRIGHT"
BRIGHT_PINNED_REV = "8c3fa985016abc6b0e914d82dd01950e0669c0b7"
BRIGHT_DOMAINS = (
    "biology", "earth_science", "economics", "psychology", "robotics", "stackoverflow",
    "sustainable_living",
)


@dataclass(frozen=True)
class BrightDocument:
    doc_id: str
    content: str


@dataclass(frozen=True)
class BrightQuery:
    query_id: str
    query: str
    excluded_ids: tuple[str, ...]


@dataclass(frozen=True)
class BrightEvalLabels:
    gold_ids: dict[str, frozenset[str]]


def _parquet_rows(path, columns):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        import pandas as pd
        yield from pd.read_parquet(path, columns=columns).to_dict(orient="records")
    else:
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=4096, columns=columns):
                yield from batch.to_pylist()


def load_bright_domain(
    bright_dir: str | Path, domain: str,
) -> tuple[list[BrightDocument], list[BrightQuery], BrightEvalLabels, dict[str, Any]]:
    """Read one short-document corpus. Project evaluation labels separately."""
    if domain not in BRIGHT_DOMAINS:
        raise ValueError(f"Unknown BRIGHT domain: {domain}")
    name = f"{domain}-00000-of-00001.parquet"
    docs_path = Path(bright_dir) / "documents" / name
    examples_path = Path(bright_dir) / "examples" / name
    documents = [
        BrightDocument(str(row["id"]), row["content"])
        for row in _parquet_rows(docs_path, ["id", "content"])
    ]
    queries = [
        BrightQuery(str(row["id"]), row["query"],
                    tuple(map(str, row["excluded_ids"])) if row["excluded_ids"] is not None else ())
        for row in _parquet_rows(examples_path, ["id", "query", "excluded_ids"])
    ]
    gold = {
        str(row["id"]): frozenset(map(str, row["gold_ids"]))
        for row in _parquet_rows(examples_path, ["id", "gold_ids"])
    }
    if len({doc.doc_id for doc in documents}) != len(documents) or len(gold) != len(queries):
        raise ValueError("Duplicate BRIGHT document or query ID")
    return documents, queries, BrightEvalLabels(gold), {
        "domain": domain, "repo": BRIGHT_REPO, "revision": BRIGHT_PINNED_REV,
        "n_documents": len(documents), "n_queries": len(queries),
        "n_excluded_total": sum(len(q.excluded_ids) for q in queries),
        "n_gold_total": sum(map(len, gold.values())),
        "documents_bytes": docs_path.stat().st_size, "examples_bytes": examples_path.stat().st_size,
    }


def chunk_document_pages(token_ids: Sequence[int], *, page_size: int = 64) -> list[list[int]]:
    if page_size <= 0:
        raise ValueError("Invalid page size")
    return [list(token_ids[i:i + page_size]) for i in range(0, len(token_ids), page_size)]


def tokenize_bright_corpus(
    documents: Sequence[BrightDocument], tokenizer, *, page_size: int = 64,
) -> tuple[list[str], list[list[int]], dict[str, Any]]:
    """Retain per-document token lists and count each partial last page once."""
    if page_size <= 0:
        raise ValueError("Invalid page size")
    doc_ids = [doc.doc_id for doc in documents]
    token_ids = [datasets._encode(tokenizer, doc.content) for doc in documents]
    return doc_ids, token_ids, {
        "n_documents": len(doc_ids), "page_size": page_size,
        "n_tokens": sum(map(len, token_ids)),
        "n_pages": sum((len(ids) + page_size - 1) // page_size for ids in token_ids),
    }
