"""Wave 4 audit records, retrieval-only transforms, geometry and evaluation panels."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
import hashlib
from itertools import islice
import json
from pathlib import Path
import random
import re
import subprocess
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from hegelkv.sota_bench import datasets
from hegelkv.sota_bench.open_domain_policy import _offsets
from hegelkv.v4.w3.contracts import (
    assert_finite_json,
    gap_positions,
    hash_bytes,
    hash_int_seq,
    safe_gap_cap,
)


@dataclass(frozen=True)
class W4ByteAccounting:
    token_id_bytes: int = 0
    posting_bytes: int = 0
    dense_index_bytes: int = 0
    scout_adapter_bytes: int = 0
    authorized_state_bytes: int = 0
    packed_kv_bytes: int = 0
    pinned_donor_bytes: int = 0
    h2d_bytes: int = 0
    workspace_bytes: int = 0
    host_ram_bytes: int = 0
    peak_device_bytes: int = 0

    @property
    def total_persistent_index_bytes(self) -> int:
        return self.posting_bytes + self.dense_index_bytes + self.scout_adapter_bytes


@dataclass(frozen=True)
class W4TimingStats:
    ingest_ms: float = 0.0
    route_ms: float = 0.0
    expand_ms: float = 0.0
    rerank_ms: float = 0.0
    h2d_ms: float = 0.0
    replay_ms: float = 0.0
    warm_ttft_ms: float = 0.0
    cold_ttft_ms: float = 0.0
    decode_8tok_ms: float = 0.0
    decode_32tok_ms: float = 0.0
    itl_ms: float = 0.0
    donor_build_ms: float = 0.0


def _json_tree(value: Any, *, frozen: bool) -> Any:
    """Snapshot nested containers on input and return detached JSON on export."""
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("Trace JSON keys must be strings")
        data = {k: _json_tree(v, frozen=frozen) for k, v in value.items()}
        return MappingProxyType(data) if frozen else data
    if isinstance(value, (list, tuple)):
        items = (_json_tree(v, frozen=frozen) for v in value)
        return tuple(items) if frozen else list(items)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported trace value of type {type(value).__name__}")


@dataclass(frozen=True)
class W4TraceRecord:
    run_id: str
    software_ref: Mapping[str, Any] | str
    tokenizer_digest: str
    encoder_digest: str
    seed: int
    gpu_model: str
    gpu_uuid: str
    dtype: str
    max_pos: int
    prompt_hash: str
    suite: str
    cohort_id: str
    pair_id: str | int | None
    world: str | int | None
    branch: str
    status: str
    effective_k: int
    ranked_proposal_ids: tuple[int, ...]
    physical_read_ids: tuple[int, ...]
    survivor_hash: str
    route_hash_rope_indep: str
    write_layout_hash: str
    read_layout_hash: str
    prefix_hash: str
    question_hash: str
    state_lineage: str | tuple[str, ...] | Mapping[str, Any] | None
    bytes: W4ByteAccounting = field(default_factory=W4ByteAccounting)
    timings: W4TimingStats = field(default_factory=W4TimingStats)
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.metrics, Mapping):
            raise TypeError("Trace metrics must be a mapping")
        for key in ("software_ref", "ranked_proposal_ids", "physical_read_ids",
                    "state_lineage", "metrics"):
            object.__setattr__(self, key, _json_tree(getattr(self, key), frozen=True))

    def to_dict(self) -> dict[str, Any]:
        record = dict(vars(self), bytes=vars(self.bytes), timings=vars(self.timings))
        assert_finite_json(record)
        return _json_tree(record, frozen=False)


def survivor_hash(indices: Sequence[int]) -> str:
    return hash_int_seq(sorted(set(indices)))


def paired_route_hash_rope_independent(
    ranked_page_ids: Sequence[int], physical_read_ids: Sequence[int],
    survivor_indices: Sequence[int],
) -> str:
    """Bind rank order and actual reads to the physical union, before positioning."""
    parts = (hash_int_seq(ranked_page_ids), hash_int_seq(physical_read_ids),
             survivor_hash(survivor_indices))
    return hash_bytes("".join(parts).encode("ascii"))


def prompt_hash(text_or_ids: str | Sequence[int]) -> str:
    if isinstance(text_or_ids, str):
        return hash_bytes(text_or_ids.encode("utf-8"))
    return hash_int_seq(text_or_ids)


def software_ref(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Collect Git metadata without refreshing the index or assuming a checkout."""
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], cwd=repo_root or Path(__file__).parent,
            stderr=subprocess.DEVNULL, timeout=5, text=True,
        ).strip()

    try:
        return {"sha": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"sha": "unknown", "dirty": "unknown"}


def file_or_dir_digest(path: str | Path) -> str:
    """Hash a portable manifest of relative names, byte lengths and file digests."""
    root = Path(path)
    if not root.exists():
        return "missing"
    if root.is_file():
        base, files = root.parent, [root]
    else:
        base = root
        files = sorted(p for p in root.rglob("*")
                       if "__pycache__" not in p.relative_to(root).parts and p.is_file())
    manifest = hashlib.sha256()
    for file in files:
        content = hashlib.sha256()
        with file.open("rb") as stream:
            while chunk := stream.read(1 << 20):
                content.update(chunk)
        manifest.update(file.relative_to(base).as_posix().encode("utf-8") + b"\0")
        manifest.update(file.stat().st_size.to_bytes(8, "little"))
        manifest.update(content.digest())
    return manifest.hexdigest()


def gpu_identity(device=None) -> dict[str, str]:
    import torch

    cpu = {"gpu_model": "cpu", "gpu_uuid": "none"}
    if device is not None and not isinstance(device, int) and torch.device(device).type != "cuda":
        return cpu
    if not torch.cuda.is_available():
        return cpu
    props = torch.cuda.get_device_properties(device)
    return {"gpu_model": props.name, "gpu_uuid": str(getattr(props, "uuid", "unknown"))}


def assert_paired_geometry_inputs(ref: Mapping[str, Any], cand: Mapping[str, Any]) -> None:
    """A missing hash on both sides is still an unauditable comparison."""
    for key in ("prefix_hash", "question_hash", "survivor_hash", "route_hash_rope_indep"):
        value = ref.get(key)
        if not isinstance(value, str) or not value.strip() or cand.get(key) != value:
            raise ValueError(f"Missing or mismatched geometry input: {key}")


# Retrieval transforms operate on copies. Reader prompts and W3 controls stay intact.
def strip_prompt_wrappers(text: str, suite: str) -> str:
    """Remove benchmark instructions from a retrieval string, retaining the query."""
    if suite not in ("nolima", "longmemeval_ku", "r6", "r6_retained", "r6_evicted"):
        raise ValueError(f"Unknown retrieval suite: {suite}")
    text = re.sub(r"^\s*<\|im_start\|>system\s*.*?<\|im_end\|>", "", text, flags=re.S)
    text = re.sub(r"<\|im_start\|>(?:user|assistant)\s*|<\|im_end\|>", "", text)
    text = re.sub(r"\s*\bAnswer:\s*$", "", text, flags=re.I)
    if suite == "nolima":
        text = re.sub(r"You will answer a question based on the following book snippet:\s*",
                      "", text, flags=re.I)
        text = re.sub(r"Use the information provided in the book snippet[^\n]*?(?=\s*Question:|$)",
                      "", text, flags=re.I | re.M)
        text = re.sub(r"Return only the final answer[^\n]*\s*$", "", text, flags=re.I)
    elif suite == "longmemeval_ku":
        text = text.replace(datasets._HISTORY.strip(), "")
        text = re.sub(r"^\s*Conversation History:\s*", "", text, flags=re.I)
        text = re.sub(r"Provide only the concise, most up-to-date answer[.]*\s*$",
                      "", text, flags=re.I)
    else:
        text = re.sub(
            r"Follow ONLY the latest update for each project to find its active "
            r"(vault|cabinet|locker), then output that \1's 4-digit code\.", "", text, flags=re.I,
        )
        text = re.sub(r"\s*\bCode:\s*$", "", text, flags=re.I)
        text = re.sub(r"Output ONLY the 4(?: digits|-digit code)\.", "", text, flags=re.I)
    # A KU date can contain a parenthesized weekday and a time with a colon.
    text = re.sub(r"^[ \t]*Question(?: \(as of [^\n]*?\))?:[ \t]*", "", text,
                  count=1, flags=re.I | re.M)
    return text.strip()


_R6_RECORD = re.compile(
    r"(?:-\s*>\s*|"
    r"^[ \t]*(?:vault|locker|cabinet|record)(?:[ \t]+[\w-]+)*?[ \t:=]+|"
    r"\bcode[ \t]*[:=][ \t]*|^[ \t]*(?=[0-9]{4}[ \t]*$))"
    r"(?<!\w)([0-9]{4})(?!\w)",
    re.I | re.M,
)


def normalize_r6_payloads(
    token_ids: Sequence[int], tokenizer, *, placeholder: str = " [CODE]", page_size: int = 64,
) -> list[int]:
    """Mask public record syntax in one continuous pass over the decoded archive.

    Map matches to the original token offsets. Replacing each overlapping ID in
    place on a copy preserves the physical page and offset of every token.
    """
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    out = list(token_ids)
    text, offsets = _offsets(tokenizer, out)
    replacement = next((
        token for word in (placeholder, " CODE", "X")
        for token in datasets._encode(tokenizer, word)
        if not re.search(r"\d", tokenizer.decode([token]))
    ), None)
    if replacement is None:
        raise ValueError("R6 masking needs a non-numeric placeholder token")
    cursor = 0
    for match in _R6_RECORD.finditer(text):
        start, stop = match.span(1)
        while cursor < len(out) and offsets[cursor][1] <= start:
            cursor += 1
        covered = start
        while cursor < len(out) and offsets[cursor][0] < stop:
            left, right = offsets[cursor]
            if left > covered:
                break
            out[cursor] = replacement
            covered = max(covered, right)
            cursor += 1
        if covered < stop:
            raise ValueError("Cannot align public R6 code to original tokens")
    return out


def resolve_gsafe_cap(
    indices: Sequence[int], next_position: int, n_online: int, max_pos: int = 32768,
    hard_cap: int = 64,
) -> int:
    """Reserve online positions and count every nonempty gap, including both ends."""
    if any(type(v) is not int or v < 0 for v in (n_online, max_pos, hard_cap)):
        raise ValueError("Online reservation, position limit and cap must be non-negative integers")
    # A unit cap contributes exactly one position per omitted run.
    _, q = gap_positions(indices, next_position, 1)
    return safe_gap_cap(len(indices), n_online, q - len(indices),
                        max_pos=max_pos, hard_cap=hard_cap)


def bounded_layout_positions(
    indices: Sequence[int], next_position: int, *, write_gap_cap: int | None,
    read_gap_cap: int | None, sink_end: int, tail_start: int, placebo: str | None = None,
) -> tuple[list[int], int, list[int], int, dict[str, Any]]:
    """Build independent write/read frames and optionally concentrate bounded slack."""
    if placebo not in (None, "all_gap_after_sink", "all_gap_before_tail"):
        raise ValueError(f"Unknown gap placebo: {placebo}")
    if placebo and write_gap_cap is None and read_gap_cap is None:
        raise ValueError("A gap placebo requires a finite cap")
    write, q_write = gap_positions(indices, next_position, write_gap_cap)
    read, q_read = gap_positions(indices, next_position, read_gap_cap)
    n = len(indices)
    slack_write, slack_read = q_write - n, q_read - n
    distinct = False
    if placebo:
        boundary = sink_end if placebo == "all_gap_after_sink" else tail_start
        cut = bisect_left(indices, boundary)

        def concentrate(slack: int) -> list[int]:
            return [i if i < cut else i + slack for i in range(n)]

        # A physical (uncapped) frame stays physical in a mixed comparison.
        new_write = concentrate(slack_write) if write_gap_cap is not None else write
        new_read = concentrate(slack_read) if read_gap_cap is not None else read
        distinct = new_write != write or new_read != read
        write, read = new_write, new_read
    return write, q_write, read, q_read, {
        "total_slack_write": slack_write,
        "total_slack_read": slack_read,
        "distinct_from_true_seam": distinct,
    }


@dataclass(frozen=True)
class W4NoLiMaItem(datasets.NoLiMaItem):
    split_kind: str


_DEPTHS = (0.10, 0.30, 0.50, 0.70, 0.90)
_W3_NOLIMA_SEED = 1  # Archived t7_32_router_1p5b_nolima.
_Placement = tuple[str, str, str, int, float]


def _dev_placements(cases, books, seed: int) -> set[_Placement]:
    """Replay the W3 sampler without rendering 100 potentially long contexts."""
    rng = random.Random(seed)
    variants = {exp: list(rows) for exp, rows in cases.items()}
    for rows in variants.values():
        rng.shuffle(rows)
    strata = datasets._strata(variants, _DEPTHS, books, rng)
    placements = set()
    for i, (exp, depth, book) in enumerate(islice(strata, 100)):
        rows = variants[exp]
        kind, test, needle, _, _, _, chars = rows[(i // len(variants)) % len(rows)]
        if "{CHAR}" in needle:
            rng.choice(chars)  # The W3 renderer shares its RNG with the strata.
        placements.add((exp, kind, test, book, depth))
    return placements


def _fresh_placements(variants, books, dev, n_items, rng) -> list[_Placement]:
    """Prefer unseen families, then unseen tuples, then unused placements."""
    seen_families = {p[0].removesuffix("Inv") for p in dev}
    seen_keys = {p[:3] for p in dev}
    seen_books = {p[3] for p in dev}
    preferred_books = [b for b in books if b not in seen_books] or list(books)
    unseen = [key for key in variants if key not in seen_keys]
    selected = []
    used = set(dev)

    def draw(keys, depths, book_ids, count):
        if not keys:
            return
        strata = datasets._strata(keys, depths, book_ids, rng)
        for key, depth, book in islice(strata, count):
            if len(selected) == n_items:
                break
            placement = (*key, book, depth)
            if placement not in used:
                selected.append(placement)
                used.add(placement)

    # The first pass through _strata visits each key exactly once.
    for known in (False, True):
        keys = [k for k in unseen if (k[0].removesuffix("Inv") in seen_families) == known]
        draw(keys, _DEPTHS, preferred_books, len(keys))
    if len(selected) < n_items:
        draw(variants, _DEPTHS, books, len(variants) * len(_DEPTHS) * len(books))
    if len(selected) < n_items:
        # Even the full five-depth product can be exhausted on tiny inventories.
        # Interleave a finer grid without reusing any development depth.
        steps = 10 * (1 + n_items // (10 * len(variants) * len(books)))
        depths = [(i + 0.5) / steps for i in range(steps)]
        draw(variants, depths, books, n_items)
    return selected


def _render_nolima(placement, variant, books, tokenizer, seq_len, page_size, prompt_mode, rng):
    """Render an explicitly selected placement with the frozen reader template."""
    exp, kind, test, book, depth = placement
    _, _, needle, query, template, gold, chars = variant
    if "{CHAR}" in needle:
        if not chars:
            raise ValueError(f"Missing character_set for NoLiMa experiment {exp}")
        name = str(rng.choice(chars))
        needle, query = needle.replace("{CHAR}", name), query.replace("{CHAR}", name)
        gold = [name]
    if not needle or not gold:
        raise ValueError(f"Missing needle or gold_answers for {exp}/{test}")
    before, after = datasets._book_slice(tokenizer, books[book], seq_len - 256, depth)
    header, suffix = template.split("{haystack}")
    if prompt_mode == "chat":
        header = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n" + header
    left = header + before + " "
    prefix, (span,) = datasets._encode_spans(
        tokenizer, left + needle + "\n" + after, [(len(left), len(left) + len(needle))],
    )
    question = suffix.replace("{question}", query)
    question += "<|im_end|>\n<|im_start|>assistant\n" if prompt_mode == "chat" else "\nAnswer:"
    return datasets.NoLiMaItem(
        exp, kind, test, book, depth, prefix, datasets._encode(tokenizer, question),
        list(map(str, gold)), span, datasets._pages([span], page_size),
    )


def load_nolima_w4_panel(
    nolima_dir, tokenizer, *, split, seq_len=16384, n_items=100, seed=42, page_size=64,
    prompt_mode="raw",
) -> tuple[list[W4NoLiMaItem], dict[str, Any]]:
    """Return items and overlap diagnostics relative to the W3 development draw."""
    if split not in ("dev_w3", "fresh_confirm", "stress_64k"):
        raise ValueError(f"Unknown NoLiMa split: {split}")
    if split == "stress_64k":
        seq_len = 65536
    if seq_len <= 256 or n_items < 0 or page_size <= 0 or prompt_mode not in ("chat", "raw"):
        raise ValueError("Invalid NoLiMa panel settings")
    kind = split
    if split != "fresh_confirm":
        items = datasets.load_nolima_items(
            nolima_dir, tokenizer, seq_len=seq_len, n_items=n_items, seed=seed,
            page_size=page_size, prompt_mode=prompt_mode,
        )
        placements = [(i.exp_id, i.question_type, i.test_id, i.book_idx, i.depth) for i in items]
        dev = set(placements[:100])
        reference_seeds = [seed]
    else:
        root = Path(nolima_dir)
        if not (root / "haystack").is_dir() and (root / "data" / "haystack").is_dir():
            root = root / "data"
        path = root / "needle_set.json"
        if not path.is_file():
            path = root / "needlesets" / path.name
        cases = datasets._nolima_cases(json.loads(path.read_text(encoding="utf-8")))
        books = datasets._read_books(root, tokenizer, seq_len)
        reference_seeds = sorted({seed, _W3_NOLIMA_SEED})
        dev = set().union(*(_dev_placements(cases, books, s) for s in reference_seeds))
        variants = {(exp, row[0], row[1]): row for exp, rows in cases.items() for row in rows}
        rng = random.Random(seed)
        placements = _fresh_placements(variants, books, dev, n_items, rng)
        items = [
            _render_nolima(p, variants[p[:3]], books, tokenizer, seq_len, page_size, prompt_mode, rng)
            for p in placements
        ]

    def overlap(key):
        return sorted(set(map(key, placements)) & set(map(key, dev)))

    families = overlap(lambda p: p[0].removesuffix("Inv"))
    shared_books = overlap(lambda p: p[3])
    if split == "fresh_confirm" and (families or shared_books):
        kind = "placement_replication"
    meta = {
        "split_kind": kind,
        "reference_seeds": reference_seeds,
        "overlapping_exp_ids": overlap(lambda p: p[0]),
        "overlapping_families": families,
        "overlapping_books": shared_books,
        "overlapping_tuples": overlap(lambda p: p[:3]),
        "overlapping_placements": sorted(set(placements) & dev),
    }
    return [W4NoLiMaItem(**vars(item), split_kind=kind) for item in items], meta


@dataclass(frozen=True)
class W4KUItem(datasets.LongMemEvalItem):
    policy: str
    evidence_cohort: str
    total_sessions: int
    kept_sessions: int
    total_evidence_sessions: int
    kept_evidence_sessions: int
    full_history_tokens: int


def _pack_ku_ids(header, sessions, order, seq_len, policy):
    """Choose the cut from public token IDs and chronological order alone."""
    full_length = len(header) + sum(map(len, sessions))
    if policy == "full_authorized_history":
        limit = full_length
    elif policy == "oldest_first":
        # W3 reserves prompt and decode space only for the native 32K control.
        limit = seq_len - 128 if seq_len == 32768 else seq_len
    else:
        limit = seq_len - 128
    limit = max(0, limit)
    prefix = header[:limit]
    if policy == "newest_complete_chronological":
        remaining = limit - len(prefix)
        newest = []
        for i in reversed(order):
            size = len(sessions[i])
            if size <= remaining:
                newest.append(i)
                remaining -= size
        order = reversed(newest)
    offsets = {}
    for i in order:
        if len(prefix) >= limit:
            break
        start = len(prefix)
        prefix.extend(sessions[i][:limit - start])
        offsets[i] = (start, len(prefix))
    return prefix, offsets, full_length


def _audit_ku_evidence(row, order, offsets, tokenizer):
    """Score complete turns against the fixed cut, keeping the original latest ID."""
    answers = set(row.get("answer_session_ids") or ())
    sids = row.get("haystack_session_ids", range(len(order)))
    sessions = row["haystack_sessions"]
    evidence = [i for i in order if sids[i] in answers or
                any(m.get("has_answer") for m in sessions[i])]
    # An annotated but missing session cannot count as retained evidence.
    total = len(evidence) + len(answers.difference(sids))
    kept, latest, earlier = 0, [], []
    for i in evidence:
        if i not in offsets:
            continue
        start, stop = offsets[i]
        ids, turns = datasets._session(tokenizer, row["haystack_dates"][i], sessions[i])
        # Without turn annotations the entire session is the evidence unit.
        required = turns or [(0, len(ids))]
        retained = [(start + a, start + b) for a, b in required if start + b <= stop]
        if len(retained) == len(required):
            kept += 1
        (latest if i == evidence[-1] else earlier).extend(retained)
    cohort = "absent"
    if latest or earlier:
        cohort = "complete" if kept == total else "partial"
    return earlier, latest, total, kept, cohort


def load_ku_w4_items(
    data_path, tokenizer, *, seq_len, policy, max_items=None, page_size=64,
    local_window=512, prompt_mode="raw",
) -> list[W4KUItem]:
    """Pack public history first. Annotate the resulting prefix without moving its cut.

    Session counts include a clipped oldest-first session if it contributes tokens.
    A kept evidence session must retain all its marked turns. Full history length
    includes the reader header and excludes the online question.
    """
    if policy not in ("oldest_first", "newest_complete_chronological", "full_authorized_history"):
        raise ValueError(f"Unknown KU packing policy: {policy}")
    if prompt_mode not in ("raw", "chat") or page_size <= 0 or local_window < 0:
        raise ValueError("Invalid KU panel settings")
    chat = prompt_mode == "chat"
    header = datasets._encode(tokenizer, datasets._HISTORY_CHAT if chat else datasets._HISTORY)
    items = []
    for row in json.loads(Path(data_path).read_text(encoding="utf-8")):
        if max_items is not None and len(items) >= max_items:
            break
        if row.get("question_type", "knowledge-update") != "knowledge-update":
            continue
        dates, sessions = row["haystack_dates"], row["haystack_sessions"]
        if len(dates) != len(sessions):
            raise ValueError("Unaligned KU dates and sessions")
        order = sorted(range(len(dates)), key=dates.__getitem__)
        encoded = []
        for date, messages in zip(dates, sessions):
            public = [{"role": m["role"], "content": m["content"]} for m in messages]
            ids, _ = datasets._session(tokenizer, date, public)
            encoded.append(ids)
        prefix, offsets, full_length = _pack_ku_ids(header, encoded, order, seq_len, policy)

        earlier, latest, total, kept, cohort = _audit_ku_evidence(row, order, offsets, tokenizer)
        pages = datasets._pages(latest, page_size)
        local = local_window > 0 and any(
            (p + 1) * page_size > len(prefix) - local_window for p in pages
        )
        question = (f"\nQuestion (as of {row['question_date']}): {row['question']}\n"
                    "Provide only the concise, most up-to-date answer.")
        question += "<|im_end|>\n<|im_start|>assistant\n" if chat else "\nAnswer:"
        items.append(W4KUItem(
            question_id=str(row["question_id"]), prefix_ids=prefix,
            question_ids=datasets._encode(tokenizer, question), gold_answer=str(row.get("answer", "")),
            evidence_spans=earlier + latest, latest_evidence_pages=pages,
            earlier_evidence_pages=datasets._pages(earlier, page_size) - pages,
            evidence_in_local_window=local, policy=policy, evidence_cohort=cohort,
            total_sessions=len(order), kept_sessions=len(offsets),
            total_evidence_sessions=total, kept_evidence_sessions=kept,
            full_history_tokens=full_length,
        ))
    return items


load_ku_fixed_pack_items = datasets.load_longmemeval_ku_items
