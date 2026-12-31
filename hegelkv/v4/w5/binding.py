"""Public R6 capture with tokenizer-local masking and W4 wire semantics."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
import re
import sys
from time import perf_counter
import weakref

from ..w4 import state as _w4
from ..w4.contracts import _R6_RECORD
from ..w4.state import BindingEntry, BindingResolution, BindingState, PublicCausalBindingIndex


_DIGIT = re.compile(r"\d")
_QUOTE = re.compile("""["'“”‘’]""")
_ENDS = (".", "!", "?", ";", "\n")
_TRIGGERS = (
    "project", "vault", "locker", "cabinet", "bank", "record", "xxxx",
    "revoke", "deprecate", "use", "reaffirm", "update", "revise", "approve",
    "switch", "choose", "trust", "keep", "adopt", "select", "route",
    "authorization", "designated", "replace",
)


def _has_trigger(text):
    lower = text.lower()
    return "X" in text or bool(_QUOTE.search(text)) or any(w in lower for w in _TRIGGERS)


class TokenPieceCache:
    """Lazily decode each vocabulary ID once. Never cache sequences or offsets.

    Cache lifetime follows tokenizer identity, even for unhashable tokenizers.
    Tokenizers without weak-reference support require a strong identity key.
    Their owners can call release() when retiring the tokenizer.
    """

    _by_id: dict[int, TokenPieceCache] = {}

    @classmethod
    def build(cls, tokenizer) -> TokenPieceCache:
        key = id(tokenizer)
        existing = cls._by_id.get(key)
        if existing is not None and existing._owner() is tokenizer:
            return existing
        cache = cls(tokenizer)
        cls._by_id[key] = cache
        return cache

    def release(self) -> None:
        """Remove this tokenizer's cache from automatic reuse."""
        key = id(self._owner())
        if self._by_id.get(key) is self:
            del self._by_id[key]

    def __init__(self, tokenizer):
        start = perf_counter()
        key = id(tokenizer)
        registry = self._by_id
        try:
            self._owner = weakref.ref(tokenizer, lambda _: registry.pop(key, None))
        except TypeError:
            self._owner = lambda: tokenizer
        self.raw_piece: dict[int, str] = {}
        self.masked_piece: dict[int, str] = {}
        self.has_digit: dict[int, bool] = {}
        self.has_delim: dict[int, bool] = {}
        self.has_trigger: dict[int, bool] = {}
        self._needs_offsets: set[int] = set()
        self._piece_bytes = 0
        self._replacement = None
        # Same placeholder choice as W4 normalize_r6_payloads(..., placeholder="X").
        for word in ("X", " CODE", "X"):
            for tid in tokenizer.encode(word, add_special_tokens=False):
                self._populate(tokenizer, (tid,))
                if not self.has_digit[tid]:
                    self._replacement = self.raw_piece[tid]
                    self.build_ms = (perf_counter() - start) * 1000
                    return
        raise ValueError("R6 masking needs a non-numeric placeholder token")

    @property
    def cache_bytes(self) -> int:
        tables = (self.raw_piece, self.masked_piece, self.has_digit, self.has_delim,
                  self.has_trigger, self._needs_offsets)
        return self._piece_bytes + sum(map(sys.getsizeof, tables))

    def _populate(self, tokenizer, ids):
        for tid in ids:
            if tid in self.raw_piece:
                continue
            raw = tokenizer.decode([tid])
            masked = _DIGIT.sub("X", raw)
            self.raw_piece[tid] = raw
            self.masked_piece[tid] = masked
            self.has_digit[tid] = raw != masked
            self.has_delim[tid] = bool(_w4._DELIMITER.search(masked))
            self.has_trigger[tid] = _has_trigger(masked)
            self._piece_bytes += len(raw.encode()) + len(masked.encode())
            if raw != masked and (len(raw) != 1 or self._replacement != "X"):
                self._needs_offsets.add(tid)

    def _mask(self, ids, tokenizer):
        try:
            pieces = list(map(self.masked_piece.__getitem__, ids))
        except KeyError:
            start = perf_counter()
            self._populate(tokenizer, ids)
            self.build_ms += (perf_counter() - start) * 1000
            pieces = list(map(self.masked_piece.__getitem__, ids))
        if not self._needs_offsets or self._needs_offsets.isdisjoint(ids):
            return pieces

        # A matched code replaces every overlapping *token* by one placeholder,
        # including tokens such as "12" and ":1234". Unmatched digits stay
        # character-masked. Never pass unmasked text to the clause scanner.
        raw = list(map(self.raw_piece.__getitem__, ids))
        text = "".join(raw)
        if (getattr(tokenizer, "is_fast", False) or "\ufffd" in text or "" in raw
                or getattr(tokenizer, "clean_up_tokenization_spaces", False)):
            # Fast offset mappings, text cleanup and split UTF-8 can all
            # disagree with the sum of separately decoded token lengths.
            masked = _w4.normalize_r6_payloads(ids, _CachedDecoder(self, tokenizer),
                                               placeholder="X")
            return list(map(self.masked_piece.__getitem__, masked))
        cursor = pos = 0
        for match in _R6_RECORD.finditer(text):
            start, stop = match.span(1)
            while pos < start and pos + len(raw[cursor]) <= start:
                pos += len(raw[cursor])
                cursor += 1
            if pos > start:
                raise ValueError("Cannot align public R6 code to original tokens")
            while pos < stop:
                pieces[cursor] = self._replacement
                pos += len(raw[cursor])
                cursor += 1
        return pieces


class _CachedDecoder:
    """Delegate non-additive offsets to W4 without re-decoding singleton IDs."""

    def __init__(self, cache, tokenizer):
        self.cache = cache
        self.tokenizer = tokenizer
        self.is_fast = getattr(tokenizer, "is_fast", False)
        self.encode = tokenizer.encode

    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs)

    def decode(self, ids):
        if len(ids) == 1:
            return self.cache.raw_piece[ids[0]]
        return self.tokenizer.decode(ids)


@dataclass(frozen=True)
class TypedResolution:
    abstained: bool
    status: str
    resolution: BindingResolution
    selected_pages: tuple[int, ...]


class FastPublicBindingIndex(PublicCausalBindingIndex):
    """Retain only W4 typed state and aggregate counters after capture."""

    __slots__ = ("ingest_ms", "scan_ms", "parse_ms", "pages_skipped_fast",
                 "pages_parsed", "cache_bytes", "cache_build_ms")

    def __init__(self):
        super().__init__()
        self._reset_metrics()

    def _reset_metrics(self):
        self.ingest_ms = self.scan_ms = self.parse_ms = self.cache_build_ms = 0.0
        self.cache_bytes = self.pages_parsed = self.pages_skipped_fast = 0

    def _pages(self, ids, tokenizer, cache, lo, hi, width):
        boundary = True
        while hi is None or lo < hi:
            page = lo // width
            end = (page + 1) * width
            if hi is not None:
                end = min(end, hi)
            if isinstance(ids, Iterator):
                batch = list(islice(ids, end - lo))
                if hi is not None and len(batch) != end - lo:
                    raise ValueError("visibility span beyond end of stream")
                if not batch:
                    break
            else:
                batch = ids[lo:end]
            if not isinstance(batch[0], int):
                batch = list(map(int, batch))
            pieces = cache._mask(batch, tokenizer)
            if end == hi or len(batch) < end - lo:
                pieces[-1] += "\n"
            lo = end
            clean = pieces[-1].endswith(_ENDS)
            if boundary and clean:
                # Check joined text so a keyword split across IDs cannot vanish.
                # Between hard delimiters there is no open unquoted clause.
                # Inside an open quote a quote-free page is inert as well.
                text = "".join(pieces)
                if not _has_trigger(text):
                    self.pages_skipped_fast += 1
                    continue
                if not _QUOTE.search(text):
                    # No seam carry or token-local apostrophe lookahead needed.
                    pieces = (text,)
            boundary = clean
            self.pages_parsed += 1
            yield page, pieces

    def ingest(self, token_ids: Iterable[int], tokenizer, *, visible_spans=None,
               page_size: int = 64, carry_tokens: int = 128,
               token_cache: TokenPieceCache | None = None) -> FastPublicBindingIndex:
        if page_size <= 0 or not 0 <= carry_tokens <= 128:
            raise ValueError("positive page size and carry in [0,128] required")
        start = perf_counter()
        cache = token_cache if token_cache is not None else TokenPieceCache.build(tokenizer)
        if cache._owner() is not tokenizer:
            raise ValueError("token cache belongs to a different tokenizer")
        self._reset_metrics()
        self.B.clear()
        self.D.clear()
        names = {}
        order = 0

        def canonical(name):
            name = " ".join(name.split())
            return names.setdefault(name.casefold(), name)

        stream = not (hasattr(token_ids, "__len__") and hasattr(token_ids, "__getitem__"))
        if stream:
            token_ids = iter(token_ids)
        cursor = 0
        for lo, hi in _w4._visible_runs(None if stream else len(token_ids), visible_spans):
            if stream and lo > cursor:
                deque(islice(token_ids, lo - cursor), maxlen=0)
            cursor = hi
            pages = self._pages(token_ids, tokenizer, cache, lo, hi, page_size)
            # A fresh W4 scanner per visible run preserves its quote, carry,
            # reported-clause suppression and source-offset semantics exactly.
            for parts in _w4._clauses(pages, carry_tokens):
                text = "".join(piece for piece, _ in parts)
                lower = text.lower()
                if "project" not in lower and "xxxx" not in lower:
                    continue
                parse_start = perf_counter()
                order = self._parse(text, parts, canonical, order)
                self.parse_ms += (perf_counter() - parse_start) * 1000
        self.cache_bytes = cache.cache_bytes
        self.cache_build_ms = cache.build_ms
        self.ingest_ms = (perf_counter() - start) * 1000
        self.scan_ms = self.ingest_ms - self.parse_ms
        return self

    def _parse(self, text, parts, canonical, order):
        if _w4._REPORTED.search(text):
            return order
        heading = _w4._HEADING.search(text)
        if heading:
            alias = canonical(heading["alias"])
            page = _w4._source(parts, heading.start("value"))
            prior = self.D.get(alias, ())
            if not prior or prior[-1] != page:
                self.D[alias] = (*prior, page)
            return order
        subjects = list(_w4._PROJECT.finditer(text))
        for i, subject in enumerate(subjects):
            stop = subjects[i + 1].start() if i + 1 < len(subjects) else len(text)
            entity = canonical(subject[1])
            page = _w4._source(parts, subject.start())
            role = None
            for clause in _w4._JOIN.split(text[subject.end():stop]):
                named = _w4._ROLE_NAME.search(clause)
                if named:
                    role = named[0].lower()
                action = _w4._ACTION.search(clause)
                if not action or _w4._NEGATIVE.search(clause):
                    continue
                if role is None:
                    known = [r for e, r in self.B if e == entity]
                    if len(known) > 1:
                        continue
                    role = known[0] if known else "vault"
                order += 1
                key = entity, role
                state = self.B.get(key, BindingState())
                entry = BindingEntry(
                    entity, role, len(state.history) + 1, canonical(action["alias"]),
                    "revoked" if action["revoke"] else "active", order, page,
                )
                history = (*state.history, entry)
                live = _w4._latest(history) if action["revoke"] else entry
                self.B[key] = BindingState(state.initial or live, live, history)
        return order

    def resolve(self, question_text: str, *, strict_conflict: bool = False) -> BindingResolution:
        result = super().resolve(question_text)
        if strict_conflict and result.status == "missing":
            # W4 returns missing when none of several explicit names match.
            public = _DIGIT.sub("X", question_text)
            entities = {m[1].casefold() for m in _w4._PROJECT.finditer(public)}
            roles = {m[0].lower() for m in _w4._ROLE_NAME.finditer(public)}
            if len(entities) > 1 or len(roles) > 1:
                return BindingResolution(status="ambiguous", intent=result.intent)
        if strict_conflict and len(result.linked_pages) > 1:
            return self._conflict(result)
        return result

    @staticmethod
    def _conflict(result):
        return BindingResolution(status="conflicting", alias=result.alias,
                                 directive_page=result.directive_page, entity=result.entity,
                                 role=result.role, intent=result.intent)

    def resolve_typed(self, question_text: str, *, strict_conflict: bool = True) -> TypedResolution:
        result = self.resolve(question_text, strict_conflict=strict_conflict)
        # Even a diagnostic non-strict lookup cannot authorize an arbitrary first read.
        if len(result.linked_pages) > 1:
            result = self._conflict(result)
        abstained = result.status != "active"
        return TypedResolution(abstained, result.status, result,
                               () if abstained else result.linked_pages)

    def build_shuffled_binding(self, seed: int) -> FastPublicBindingIndex:
        shuffled = super().build_shuffled_binding(seed)
        result = FastPublicBindingIndex()
        result.B, result.D = shuffled.B, shuffled.D
        return result
