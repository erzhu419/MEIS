"""Deterministic archive/question splits. Supervision stays on the evaluator side."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import re
import warnings

from torch import Tensor

from ..interface import Config
from ..r6_qwen_adapter import R6Pair, _qwen_pair


@dataclass(frozen=True)
class R6EvalItem:
    pair_id: int
    world: int  # 0 reaffirm, 1 revise
    prefix_ids: list[int]
    question_ids: list[int]
    unrelated_question_ids: list[int]
    excluded_pages: set[int]
    directive_page: int
    directives: Tensor = field(compare=False, repr=False)
    gold_answer: str
    stale_answer: str
    unrelated_answer: str
    gold_page: int
    stale_page: int
    unrelated_page: int
    raw_r6_pair: R6Pair = field(compare=False, repr=False)


@dataclass(frozen=True)
class LongMemEvalItem:
    question_id: str
    prefix_ids: list[int]
    question_ids: list[int]
    gold_answer: str
    evidence_spans: list[tuple[int, int]]
    latest_evidence_pages: set[int]
    earlier_evidence_pages: set[int]
    evidence_in_local_window: bool


@dataclass(frozen=True)
class NoLiMaItem:
    exp_id: str
    question_type: str
    test_id: str
    book_idx: int
    depth: float
    prefix_ids: list[int]
    question_ids: list[int]
    gold_answers: list[str]
    needle_span: tuple[int, int]
    gold_needle_pages: set[int]


def _encode(tokenizer, text):
    return list(tokenizer.encode(text, add_special_tokens=False))


def _pages(spans, page_size):
    return {p for lo, hi in spans for p in range(lo // page_size, (hi - 1) // page_size + 1)}


def _encode_spans(tokenizer, text, spans):
    """Map character intervals to overlapping token intervals in a single encoding."""
    if not spans:
        return _encode(tokenizer, text), []
    if getattr(tokenizer, "is_fast", False) or hasattr(tokenizer, "backend_tokenizer"):
        result = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = list(result["input_ids"]), result["offset_mapping"]
    else:
        ids, offsets = _encode(tokenizer, text), []
        pos = i = 0
        while i < len(ids):
            # A byte tokenizer may need up to four tokens for one character.
            end = i + 1
            piece = tokenizer.decode(ids[i:end])
            while not text.startswith(piece, pos) and end < min(i + 4, len(ids)):
                end += 1
                piece = tokenizer.decode(ids[i:end])
            if not text.startswith(piece, pos):
                raise ValueError("Need a tokenizer with offset mappings or reversible tokens")
            offsets.extend([(pos, pos + len(piece))] * (end - i))
            pos += len(piece)
            i = end
    bounds = []
    for start, stop in spans:
        covered = [i for i, (a, b) in enumerate(offsets) if a < stop and b > start]
        if not covered:
            raise ValueError("Evidence span contains no tokens")
        bounds.append((covered[0], covered[-1] + 1))
    return ids, bounds


def _r6_answers(pair, tokenizer, page_size):
    ids = pair.prefix_ids.tolist()
    positions = pair.payload_positions.tolist()
    answers = []
    for role, page in enumerate(pair.gold_pages):
        candidates = [p for p in positions if p // page_size == page]
        # Packed archives hold two independently shuffled records per page.
        # The rebind preserves record order and gives the live slots unique
        # identifiers. Always read the actual answer from the original archive.
        if len(candidates) > 1:
            if role < 2:
                slot = pair.fresh_payloads.tolist().index(pair.fresh_answers[role].tolist())
                candidates = [p for p in candidates if p == positions[slot]]
            else:
                registry = tokenizer.decode(ids[:pair.initial_end])
                match = re.search(r"officially uses (\w+ \w+)\.", registry)
                if not match:
                    raise ValueError("Unable to identify unrelated R6 binding in packed archive")
                candidates = [p for p in candidates
                              if tokenizer.decode(ids[page * page_size:p]).endswith(match[1] + " -> ")]
        if len(candidates) != 1:
            raise ValueError(f"Expected one matching R6 payload on page {page}")
        pos, = candidates
        answer = tokenizer.decode(ids[pos:pos + 4])
        if not re.fullmatch(r"[0-9]{4}", answer):
            raise ValueError("R6 payload did not decode to exactly four digits")
        answers.append(answer)
    return answers


def _r6_question(tokenizer, tokens, prompt_mode):
    # Stage 0A already opens a user turn on ChatML models and appends either
    # the assistant header or a plain completion cue to each question.
    original = tokenizer.decode(list(tokens))
    question, chat_end, _ = original.partition("<|im_end|>")
    question = question.removesuffix(" Code: ")
    if prompt_mode == "raw":
        return _encode(tokenizer, f"\n\nQuestion: {question}\nAnswer: ")
    if chat_end:
        return list(tokens)
    if not hasattr(tokenizer, "apply_chat_template"):
        return _encode(tokenizer, f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
    chat = tokenizer.apply_chat_template(
        [{"role": "system", "content": "Output ONLY the 4-digit code."},
         {"role": "user", "content": question}],
        tokenize=False, add_generation_prompt=True,
    )
    return _encode(tokenizer, chat)


def load_r6_items(tokenizer, seq_len, split="test", n_pairs=64, seed=1, evicted=True,
                  page_size=64, local_window=512, prompt_mode="raw") -> list[R6EvalItem]:
    """Return adjacent matched worlds sharing the exact raw pair used by MEIS."""
    if split not in ("dev", "test") or prompt_mode not in ("raw", "chat"):
        raise ValueError("Expected R6 split dev/test and prompt_mode raw/chat")
    cfg = Config(page=page_size, local_window=local_window, top_pages=1)
    pair_seed = random.Random(f"v3/r6/{split}/{seed}/{seq_len}").getrandbits(63)
    items = []
    for index in range(n_pairs):
        pair = _qwen_pair(tokenizer, seq_len, cfg, split, pair_seed, index)
        answers = _r6_answers(pair, tokenizer, page_size)
        questions = [_r6_question(tokenizer, q, prompt_mode) for q in pair.questions[:2]]
        start = pair.directive_start
        page = start // page_size
        prefix = pair.prefix_ids.tolist()
        if evicted:
            prefix[page * page_size:(page + 1) * page_size] = pair.neutral_page.tolist()
        for world in (0, 1):
            if not evicted:
                prefix = prefix.copy()
                prefix[start:start + pair.directives.size(1)] = pair.directives[world].tolist()
            items.append(R6EvalItem(
                index, world, prefix, *questions, {page} if evicted else set(), page, pair.directives,
                answers[world], answers[1 - world], answers[2],
                pair.gold_pages[world], pair.gold_pages[1 - world], pair.gold_pages[2], pair,
            ))
    return items


_HISTORY = (
    "You are a helpful assistant with long-term conversation memory. Answer concisely using "
    "ONLY the most up-to-date fact from the history.\n\nConversation History:\n\n"
)
_HISTORY_CHAT = (
    "<|im_start|>system\nYou are a helpful assistant with long-term memory. "
    "Answer concisely using ONLY the most up-to-date information.<|im_end|>\n"
    "<|im_start|>user\nConversation History:\n\n"
)


def _session(tokenizer, date, messages):
    text = f"[Session {date}]\n"
    marked = []
    for message in messages:
        line = f"{message['role'].capitalize()}: {message['content']}"
        if message.get("has_answer") is True:
            marked.append((len(text), len(text) + len(line)))
        text += line + "\n"
    return _encode_spans(tokenizer, text + "\n", marked)


def _pack_history(tokenizer, row, header, seq_len, page_size, local_window, prompt_mode="raw"):
    dates = row["haystack_dates"]
    sids = row["haystack_session_ids"]
    answers = set(row.get("answer_session_ids") or ())
    sessions, evidence = [], []
    for i in sorted(range(len(dates)), key=lambda i: (dates[i], i)):
        ids, marked = _session(tokenizer, dates[i], row["haystack_sessions"][i])
        if sids[i] in answers or marked:
            evidence.append(len(sessions))
        sessions.append((ids, marked))

    keep = [0] * len(sessions)
    for i in evidence:
        keep[i] = len(sessions[i][0])
    required = len(header) + sum(keep)
    if required > seq_len:
        return None
    remaining = max(0, seq_len - 128 - required)
    latest = evidence[-1] if evidence else -1
    # First reserve a chronological tail. Then fill from the beginning,
    # extending an already allocated distractor in place if budget remains.
    for first, limit in ((latest + 1, local_window + 128), (0, remaining)):
        for i in range(first, len(sessions)):
            take = min(limit, remaining, len(sessions[i][0]) - keep[i])
            keep[i] += take
            remaining -= take
            limit -= take
            if not remaining or not limit:
                break

    prefix, spans, latest_spans, earlier_spans = list(header), [], [], []
    separator = _encode(tokenizer, "\n\n")
    for i, ((ids, marked), n) in enumerate(zip(sessions, keep)):
        if not n:
            continue
        start = len(prefix)
        if n < len(ids):
            if n > len(separator):
                prefix.extend(ids[:n - len(separator)] + separator)
            continue
        prefix.extend(ids)
        if i in evidence:
            spans.append((start, len(prefix)))
            turn_spans = [(start + a, start + b) for a, b in marked] or spans[-1:]
            if i == latest:
                latest_spans = turn_spans
            else:
                earlier_spans.extend(turn_spans)
    latest_pages = _pages(latest_spans, page_size)
    earlier = _pages(earlier_spans, page_size) - latest_pages
    remote_end = max(0, len(prefix) - local_window)
    in_window = local_window > 0 and any((p + 1) * page_size > remote_end for p in latest_pages)
    if prompt_mode == "chat":
        question = (f"\nQuestion (as of {row['question_date']}): {row['question']}\n"
                    "Provide only the concise, most up-to-date answer.<|im_end|>\n<|im_start|>assistant\n")
    else:
        question = (f"\nQuestion (as of {row['question_date']}): {row['question']}\n"
                    "Provide only the concise, most up-to-date answer.\nAnswer:")
    return LongMemEvalItem(str(row["question_id"]), prefix, _encode(tokenizer, question),
                           str(row["answer"]), spans, latest_pages, earlier, in_window)


def load_longmemeval_ku_items(data_path, tokenizer, seq_len, max_items=None, page_size=64,
                              local_window=512, *, skipped: list[str] | None = None,
                              prompt_mode: str = "raw") -> list[LongMemEvalItem]:
    """Pack each history independently. Report records whose evidence alone cannot fit."""
    if prompt_mode not in ("raw", "chat"):
        raise ValueError("Expected prompt_mode raw/chat")
    rows = json.loads(Path(data_path).read_text(encoding="utf-8"))
    header = _encode(tokenizer, _HISTORY_CHAT if prompt_mode == "chat" else _HISTORY)
    items = []
    for row in rows:
        if row["question_type"] != "knowledge-update":
            continue
        item = _pack_history(tokenizer, row, header, seq_len, page_size, local_window, prompt_mode)
        if item is None:
            qid = str(row["question_id"])
            warnings.warn(f"Skipping {qid}: full evidence and header exceed {seq_len} tokens",
                          stacklevel=2)
            if skipped is not None:
                skipped.append(qid)
            continue
        items.append(item)
        if max_items and len(items) >= max_items:
            break
    return items


# Adobe NoLiMa, evaluation/run_tests.py, DEFAULT_TASK_TEMPLATE.
_TASK_TEMPLATE = (
    "You will answer a question based on the following book snippet:\n\n{haystack}\n\n"
    "Use the information provided in the book snippet to answer the question. Your answer "
    "should be short and based on either explicitly stated facts or strong, logical inferences."
    "\n\nQuestion: {question}\n\n Return only the final answer with no additional explanation or reasoning."
)


def _nolima_cases(configs):
    """Expand each experiment's question types and tests in file order."""
    cases = {}
    for config in configs:
        exp_id = str(config["id"])
        template = config.get("task_template", _TASK_TEMPLATE)
        for kind, question in config["questions"].items():
            for test_id, test in config["tests"].items():
                needle, query = config["needle"], question
                for i, value in enumerate(test.get("input_args", ()), 1):
                    key = "{" + str(i) + "}"
                    needle = needle.replace(key, str(value))
                    query = query.replace(key, str(value))
                gold = test.get("gold_answers", [])
                if isinstance(gold, str):
                    gold = [gold] if gold else []
                cases.setdefault(exp_id, []).append((
                    kind, test_id, needle, query, template, gold, config.get("character_set"),
                ))
    return cases


def _balanced_pairs(left, right):
    # Each diagonal visits lcm(n, m) distinct pairs before repeating. The
    # gcd(n, m) starting offsets cover the entire product without duplicates.
    n, m = len(left), len(right)
    for offset in range(math.gcd(n, m)):
        for i in range(math.lcm(n, m)):
            yield left[i % n], right[(i + offset) % m]


def _strata(experiments, depths, books, rng):
    experiments, depths, books = list(experiments), list(depths), list(books)
    if not experiments or not depths or not books:
        raise ValueError("NoLiMa requires experiments, depths and books")
    while True:
        for axis in (experiments, depths, books):
            rng.shuffle(axis)
        # Balance depth/book combinations even on a small subset of experiments.
        placements = list(_balanced_pairs(depths, books))
        for (depth, book), exp_id in _balanced_pairs(placements, experiments):
            yield exp_id, depth, book


def _read_books(root, tokenizer, seq_len):
    books, newline = {}, {}
    for index in range(1, 6):
        path = root / "haystack" / f"rand_book_{index}.txt"
        if not path.is_file():
            path = path.parent / "rand_shuffle" / path.name
        if not path.is_file():
            continue
        ids = _encode(tokenizer, path.read_text(encoding="utf-8"))
        if len(ids) < seq_len:
            raise ValueError(f"{path} is too short for seq_len={seq_len} ({len(ids)} tokens)")
        for token in set(ids) - newline.keys():
            newline[token] = "\n" in tokenizer.decode([token])
        lines = [i for i, token in enumerate(ids) if newline[token]]
        if not lines:
            raise ValueError(f"{path} has no newline boundary for needle placement")
        books[index] = ids, lines
    if not books:
        raise FileNotFoundError(f"No rand_book_*.txt found under {root / 'haystack'}")
    return books


def _book_slice(tokenizer, book, length, depth):
    """NoLiMa's first newline at or past the requested depth, with bounded ends."""
    ids, lines = book
    index = bisect_left(lines, (length + 1) * depth)
    cut = lines[min(index, len(lines) - 1)]
    start = max(0, cut - min(round(length * depth), length - 1))
    start = min(start, len(ids) - length)
    before = tokenizer.decode(ids[start:cut + 1]).rsplit("\n", 1)[0]
    after = tokenizer.decode(ids[cut + 1:start + length])
    return before, after


def load_nolima_items(nolima_dir, tokenizer, seq_len, n_items=100,
                      depths=(0.10, 0.30, 0.50, 0.70, 0.90), seed=42, page_size=64,
                      prompt_mode: str = "raw") -> list[NoLiMaItem]:
    """Sample experiments, book indices and depths without wrapping short books."""
    if seq_len <= 256 or not all(0 <= d <= 1 for d in depths):
        raise ValueError("NoLiMa requires seq_len > 256 and depths in [0, 1]")
    if prompt_mode not in ("raw", "chat"):
        raise ValueError("Expected prompt_mode raw/chat")
    root = Path(nolima_dir)
    if not (root / "haystack").is_dir() and (root / "data" / "haystack").is_dir():
        root = root / "data"
    path = root / "needle_set.json"
    if not path.is_file():
        path = root / "needlesets" / path.name
    cases = _nolima_cases(json.loads(path.read_text(encoding="utf-8")))
    books = _read_books(root, tokenizer, seq_len)
    rng = random.Random(seed)
    for variants in cases.values():
        rng.shuffle(variants)
    strata = _strata(cases, depths, books, rng)
    items = []
    for i in range(n_items):
        exp_id, depth, book_idx = next(strata)
        variants = cases[exp_id]
        kind, test_id, needle, query, template, gold, chars = variants[(i // len(cases)) % len(variants)]
        if "{CHAR}" in needle:
            if not chars:
                raise ValueError(f"Missing character_set for NoLiMa experiment {exp_id}")
            selected = str(rng.choice(chars))
            needle = needle.replace("{CHAR}", selected)
            query = query.replace("{CHAR}", selected)
            gold = [selected]
        if not gold or not needle:
            raise ValueError(f"Missing needle or gold_answers for {exp_id}/{test_id}")
        before, after = _book_slice(tokenizer, books[book_idx], seq_len - 256, depth)
        header, suffix = template.split("{haystack}")
        if prompt_mode == "chat":
            header = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n" + header
        left = header + before + " "
        prefix, (span,) = _encode_spans(tokenizer, left + needle + "\n" + after,
                                        [(len(left), len(left) + len(needle))])
        if prompt_mode == "chat":
            question = suffix.replace("{question}", query) + "<|im_end|>\n<|im_start|>assistant\n"
        else:
            question = suffix.replace("{question}", query) + "\nAnswer:"
        items.append(NoLiMaItem(
            exp_id, kind, test_id, book_idx, depth, prefix, _encode(tokenizer, question),
            [str(answer) for answer in gold], span, _pages([span], page_size),
        ))
    return items
