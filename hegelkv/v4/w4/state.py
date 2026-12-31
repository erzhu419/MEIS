"""Causal R6 linking. Only the visibility filter handles original token IDs."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import astuple, dataclass, replace
from itertools import islice
import json
import random
import re
from typing import Literal

from .contracts import normalize_r6_payloads


@dataclass(frozen=True)
class BindingEntry:
    entity: str
    role: str
    version: int
    alias: str
    status: Literal["active", "revoked"]
    occurrence_order: int
    source_page: int


@dataclass(frozen=True)
class BindingState:
    initial: BindingEntry | None = None
    live: BindingEntry | None = None
    history: tuple[BindingEntry, ...] = ()


@dataclass(frozen=True)
class BindingResolution:
    alias: str | None = None
    linked_pages: tuple[int, ...] = ()
    directive_page: int | None = None
    stale_pages: tuple[int, ...] = ()
    status: str = "missing"
    entity: str | None = None
    role: str | None = None
    intent: str = "live"


_ROLE = r"(?:vault|locker|cabinet|bank)"
_WORD = r"[a-z][a-z_-]*"
_ROLE_NAME = re.compile(rf"\b{_ROLE}\b", re.I)
_PROJECT = re.compile(rf"\bProject\s+({_WORD})\b", re.I)
_INITIAL = re.compile(r"\b(?:initial(?:ly)?|historical|original(?:ly)?|first|opening)\b", re.I)
_REPORTED = re.compile(
    r"\b(?:rumou?r|unverified|draft|previously claimed|hypothetical(?:ly)?|"
    r"reportedly|false notice|suppose|if|would|might|could)\b", re.I,
)
_NEGATIVE = re.compile(r"\b(?:never|not|no longer|without)\b|n['’]t\b", re.I)
# Clauses may put a rejected alternative before the approved one.
_JOIN = re.compile(r"\s*,\s*|\s+\b(?:and|but|then)\b\s+", re.I)
_ACTION = re.compile(
    rf"\b(?:(?P<revoke>revokes?|deprecates?)|"
    rf"(?:initially\s+used|(?:officially\s+)?uses?|reaffirms?|"
    rf"(?:updates?|revises?)(?:\s+(?:its\s+{_ROLE}\s+)?to)?|"
    rf"approves?|switches\s+to|chooses|trusts|keeps|adopts|selects|"
    rf"routes?\s+through|authorization\s+(?:was\s+|is\s+)?transferred\s+to|"
    rf"designated\s+{_ROLE}\s+is|replaces?\s+.+?\s+with))\s+"
    rf"(?:(?:the\s+)?{_ROLE}\s+)?(?P<alias>{_WORD}(?:\s+{_WORD})*)\s*$", re.I,
)
_HEADING = re.compile(
    rf"\b(?:record\s*[:=-]?\s*)?(?:{_ROLE}|record)\s+"
    rf"(?P<alias>{_WORD}(?:[ \t]+{_WORD})*?)"
    rf"(?:\s*(?:-\s*>|(?:code\s*)?[:=])\s*|\s+)(?P<value>X{{4}})\s*$", re.I,
)
_DELIMITER = re.compile(r"""[.!?;\n"'“”‘’]""")
_QUOTES = {'"': '"', "'": "'", '“': '”', '‘': '’'}


def _visible_runs(length, visible_spans):
    """Never concatenate across a cut, even for partial clauses or headings."""
    if visible_spans is None:
        if length != 0:
            yield 0, length
        return
    start, end = None, 0
    for lo, hi in visible_spans:
        if not end <= lo < hi or (length is not None and hi > length):
            raise ValueError("expected ordered, disjoint, half-open visibility spans")
        if start is None or lo != end:
            if start is not None:
                yield start, end
            start = lo
        end = hi
    if start is not None:
        yield start, end


def _public_pages(ids, tokenizer, lo, hi, width):
    """Redact before lexing. A seam or visibility cut can split even the digits.

    Normalization alone cannot see a complete record in that case. Replace
    every residual digit (including the instruction's numeral) as well.
    """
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
        masked = normalize_r6_payloads(batch, tokenizer, page_size=width, placeholder="X")
        pieces = [re.sub(r"\d", "X", tokenizer.decode([i])) for i in masked]
        if end == hi or len(batch) < end - lo:
            # Close an unterminated final line before applying the seam limit.
            pieces[-1] += "\n"
        yield page, pieces
        lo = end


def _clauses(pages, carry):
    """Yield each unquoted clause once, retaining at most carry tokens at seams."""
    pending = deque()
    quote = None
    reported = False
    previous = ""
    for page, pieces in pages:
        for i, piece in enumerate(pieces):
            start = 0
            for mark in _DELIMITER.finditer(piece):
                char = mark.group()
                left = piece[mark.start() - 1] if mark.start() else previous
                if char in ("'", "’") and left.isalnum():
                    right = piece[mark.end():] or (pieces[i + 1] if i + 1 < len(pieces) else "")
                    if not quote or right[:1].isalnum():
                        continue  # Possessives and contractions.
                before = piece[start:mark.start()]
                start = mark.end()
                if before and not quote:
                    pending.append((before, page))
                if quote:
                    if char == quote:
                        quote = None
                    continue
                if char in _QUOTES:
                    quote = _QUOTES[char]
                    pending.append((" ", page))
                else:
                    if pending and not reported:
                        yield pending
                    pending.clear()
                    reported = False
            if not quote and piece[start:]:
                pending.append((piece[start:], page))
            previous = piece[-1:]
        if len(pending) > carry and _REPORTED.search("".join(s for s, _ in pending)):
            reported = True
        while len(pending) > carry:
            pending.popleft()
    if pending and not reported:
        yield pending


def _source(parts, offset):
    for text, page in parts:
        if offset < len(text):
            return page
        offset -= len(text)
    raise ValueError("clause offset outside public tokens")


def _latest(history):
    """A revocation invalidates earlier approvals of that alias only."""
    revoked = set()
    for entry in reversed(history):
        name = entry.alias.casefold()
        if entry.status == "revoked":
            revoked.add(name)
        elif name not in revoked:
            return entry
    return None


class PublicCausalBindingIndex:
    """A single capture. No tokenizer, token stream, or lexical cache is retained."""

    __slots__ = ("B", "D")

    def __init__(self):
        self.B: dict[tuple[str, str], BindingState] = {}
        self.D: dict[str, tuple[int, ...]] = {}

    def ingest(self, token_ids: Iterable[int], tokenizer, *, visible_spans=None,
               page_size: int = 64, carry_tokens: int = 128) -> PublicCausalBindingIndex:
        if page_size <= 0 or not 0 <= carry_tokens <= 128:
            raise ValueError("positive page size and carry in [0,128] required")
        self.B.clear()
        self.D.clear()
        order = 0
        names = {}

        def canonical(name):
            name = " ".join(name.split())
            return names.setdefault(name.casefold(), name)

        # Random-access archives can skip hidden IDs altogether. On a forward
        # stream, discard each gap without decoding or buffering its contents.
        stream = not (hasattr(token_ids, "__len__") and hasattr(token_ids, "__getitem__"))
        if stream:
            token_ids = iter(token_ids)
        length = None if stream else len(token_ids)
        cursor = 0
        for lo, hi in _visible_runs(length, visible_spans):
            if stream and lo > cursor:
                deque(islice(token_ids, lo - cursor), maxlen=0)
            cursor = hi
            pages = _public_pages(token_ids, tokenizer, lo, hi, page_size)
            for parts in _clauses(pages, carry_tokens):
                text = "".join(piece for piece, _ in parts)
                if _REPORTED.search(text):
                    continue
                heading = _HEADING.search(text)
                if heading:
                    alias = canonical(heading["alias"])
                    # The code can begin a page after its heading.
                    page = _source(parts, heading.start("value"))
                    prior = self.D.get(alias, ())
                    if not prior or prior[-1] != page:
                        self.D[alias] = (*prior, page)
                    continue
                subjects = list(_PROJECT.finditer(text))
                for i, subject in enumerate(subjects):
                    stop = subjects[i + 1].start() if i + 1 < len(subjects) else len(text)
                    entity = canonical(subject[1])
                    page = _source(parts, subject.start())
                    role = None
                    for clause in _JOIN.split(text[subject.end():stop]):
                        named = _ROLE_NAME.search(clause)
                        if named:
                            role = named[0].lower()
                        action = _ACTION.search(clause)
                        if not action or _NEGATIVE.search(clause):
                            continue
                        if role is None:
                            known = [r for e, r in self.B if e == entity]
                            if len(known) > 1:
                                continue
                            role = known[0] if known else "vault"
                        order += 1
                        key = (entity, role)
                        state = self.B.get(key, BindingState())
                        entry = BindingEntry(
                            entity, role, len(state.history) + 1,
                            canonical(action["alias"]),
                            "revoked" if action["revoke"] else "active", order, page,
                        )
                        history = (*state.history, entry)
                        live = _latest(history) if action["revoke"] else entry
                        self.B[key] = BindingState(state.initial or live, live, history)
        return self

    def resolve(self, question_text: str) -> BindingResolution:
        """Resolve a public question without choosing a fallback page."""
        question_text = re.sub(r"\d", "X", question_text)
        intent = "initial" if _INITIAL.search(question_text) else "live"
        entities = {m[1].casefold() for m in _PROJECT.finditer(question_text)}
        if not entities:
            words = set(re.findall(rf"\b{_WORD}\b", question_text.casefold()))
            entities = {e.casefold() for e, _ in self.B if e.casefold() in words}
        roles = {m[0].lower() for m in _ROLE_NAME.finditer(question_text)}
        keys = [(e, r) for e, r in self.B if e.casefold() in entities and (not roles or r in roles)]
        if len(keys) != 1 or len(entities) != 1 or len(roles) > 1:
            return BindingResolution(status="ambiguous" if keys else "missing", intent=intent)
        entity, role = keys[0]
        state = self.B[entity, role]
        entry = state.initial if intent == "initial" else state.live
        if entry is None:
            return BindingResolution(status="revoked", entity=entity, role=role, intent=intent)
        linked = self.D.get(entry.alias, ())
        stale = {page for old in state.history if old.status == "active"
                 for page in self.D.get(old.alias, ()) if page not in linked}
        return BindingResolution(
            entry.alias, linked, entry.source_page, tuple(sorted(stale)),
            "active" if linked else "unlinked", entity, role, intent,
        )

    def evict_raw_and_unapproved(self) -> None:
        """All non-typed data is local to ingest and already gone on return."""

    def swap_live_state_from(self, other: PublicCausalBindingIndex) -> None:
        """Intervene only on live cells. The donor, initial state and D stay fixed."""
        for key, state in self.B.items():
            self.B[key] = replace(state, live=other.B.get(key, BindingState()).live)

    def erase_live_state(self) -> None:
        for key, state in self.B.items():
            initial = state.initial
            self.B[key] = BindingState(initial, initial, (initial,) if initial else ())

    def build_shuffled_binding(self, seed: int) -> PublicCausalBindingIndex:
        result = PublicCausalBindingIndex()
        result.B = self.B.copy()
        links = list(self.D.values())
        random.Random(seed).shuffle(links)
        result.D = dict(zip(self.D, links))
        return result

    def serialize(self) -> bytes:
        """Compact deterministic wire format. Each history event is stored once."""
        bindings = []
        for key, state in sorted(self.B.items()):
            def ref(entry):
                if entry is None:
                    return None
                # A swapped live event need not occur in the recipient history.
                return entry.version if entry in state.history else astuple(entry)

            events = [(e.version, e.alias, e.status, e.occurrence_order, e.source_page)
                      for e in state.history]
            bindings.append([*key, ref(state.initial), ref(state.live), events])
        return json.dumps({"B": bindings, "D": self.D}, sort_keys=True,
                          separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    @property
    def state_bytes(self) -> int:
        return len(self.serialize())
