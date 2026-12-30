"""Training-free temporal routing. Only rendered tokens and public features enter here."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, field
import math
import re
from typing import Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class PublicUnit:
    lo: int
    hi: int
    session_idx: int
    turn_idx: int
    text: str
    can_write: bool
    page_weights: dict[int, float]


@dataclass(frozen=True)
class PublicDocInput:
    prefix_ids: list[int]
    question_ids: list[int]
    page_size: int
    local_window: int
    sink_pages: int
    n_remote: int
    eligible_page_ids: list[int]
    top_k: int
    unit_spans: Sequence[tuple[int, int]] | None = None
    unit_l12: Tensor | None = None
    unit_l20: Tensor | None = None
    q_l12: Tensor | None = None
    q_l20: Tensor | None = None
    units: Sequence[PublicUnit] = ()
    raw_question: str = ""
    unit_valid: Tensor | None = None


@dataclass(frozen=True)
class PublicQuestionFeatures:
    """The only outputs of the dense question pass used by the detector."""
    q_l12: Tensor | None
    q_l20: Tensor | None = None


@dataclass(frozen=True)
class Detection:
    role: str
    activated: bool = False
    g: float = 0.
    scan_count: int = 0
    old_unit: int | None = None
    new_unit: int | None = None
    initial_unit: int | None = None
    prev_distinct_unit: int | None = None
    old_page_weights: dict[int, float] = field(default_factory=dict)
    new_page_weights: dict[int, float] = field(default_factory=dict)
    similarity: float = 0.
    relevance: float = 0.
    replace: bool = False


def _offsets(tokenizer, ids):
    """Re-tokenization is safe only on an exact ID round trip.

    Separately encoded pieces can merge at a boundary. For the fallback, decode
    the original pieces, accounting for UTF-8 characters split across tokens.
    """
    ids = list(ids)
    text = tokenizer.decode(ids)
    if getattr(tokenizer, "is_fast", False):
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if list(enc["input_ids"]) == ids:
            return text, list(enc["offset_mapping"])
    pos, i, offsets = 0, 0, []
    while i < len(ids):
        end = i + 1
        piece = tokenizer.decode(ids[i:end])
        while not text.startswith(piece, pos) and end < len(ids):
            end += 1
            piece = tokenizer.decode(ids[i:end])
        if not piece or not text.startswith(piece, pos):
            raise ValueError("cannot map original tokens to the decoded document")
        stop = pos + len(piece)
        if end == i + 1:
            offsets.append((pos, stop))
        else:
            for t in range(i, end):
                left = tokenizer.decode(ids[i:t]).rstrip("\ufffd")
                right = tokenizer.decode(ids[t + 1:end]).lstrip("\ufffd")
                offsets.append((pos + len(left), stop - len(right)))
        i, pos = end, stop
    if pos != len(text):
        raise ValueError("incomplete token alignment")
    return text, offsets


def extract_raw_question(tokenizer, question_ids) -> tuple[str, tuple[int, int]]:
    text, offsets = _offsets(tokenizer, question_ids)
    # The date may include a parenthesized weekday and a time with its own colon.
    header = re.search(r"(?im)^\s*Question(?:[ \t]*\(as of [^()\n]*"
                       r"(?:\([^()\n]*\)[^()\n]*)*\))?\s*:\s*", text)
    start = header.end() if header else 0
    suffix = re.search(r"(?i)Provide only the concise|Return only the final answer|"
                       r"<\|im_end\|>|\n\s*Answer:", text[start:])
    end = start + suffix.start() if suffix else len(text)
    raw = text[start:end].strip()
    if not raw:
        raise ValueError("empty question")
    start = text.index(raw, start, end)
    end = start + len(raw)
    lo = bisect_right([b for _, b in offsets], start)
    hi = bisect_left([a for a, _ in offsets], end)
    if hi <= lo:
        raise ValueError("empty question token span")
    return raw, (lo, hi)


_MARKER = re.compile(r"(?im)^[ \t]*(?:\[Session[ \t]+[^\]\n]+\]|(User|Assistant):)")
_REJECT = re.compile(
    r"""[?？"“”‘«»]|(?<!\w)'|'(?!\w)|\b(?:if|would|might|could|may(?!\s+\d)|should|not|no|never|"""
    r"perhaps|maybe|unless|suppose|wish|hypothetically|without)\b|n['’]t\b", re.I)
_FIRST_PERSON = re.compile(r"\b(?:i|me|my|mine|we|our|ours)\b", re.I)
_NAME = r"[A-Z][a-zA-Z]+(?:[ \t]+[A-Z][a-zA-Z]+)*"


def _assertion(text: str, role: str) -> bool:
    if role == "assistant" or (role == "prose" and not _FIRST_PERSON.search(text)):
        return False
    if _REJECT.search(text) or re.match(
            r"(?i)^(?:who|where|when|what|why|how|which|can|do|did|does|is|are|was|were|"
            r"please|tell|show|give|help|explain|suggest|imagine|pretend)\b", text):
        return False
    if len(re.findall(r"\b\w+\b", text)) < 2:
        return False
    if re.search(r"(?i)\b(?:and|or)\b", text):
        values = [m for m in _VALUE.finditer(text) if m.lastgroup != "name"]
        if len(values) > 1 and not re.search(r"(?i)\bfrom .+ to\b", text):
            return False
    # Multiple named subjects or coordinated owners are deliberately conservative.
    names = [m for m in re.finditer(r"\b" + _NAME + r"\b", text)
             if m[0].lower() not in _STOP and not re.fullmatch(_MONTH, m[0], re.I)]
    transition = len(names) == 2 and re.search(r"(?i)\bfrom .+ to\b", text)
    return (len(names) <= 1 or bool(transition)) and not re.search(
        r"(?i)\b(?:and|or|with)\s+(?:i|you|we|he|she|they|my|our|his|her|their)\b", text)


def parse_public_units(tokenizer, prefix_ids, page_size, n_remote, eligible_page_ids) -> list[PublicUnit]:
    """Split rendered turns into assertions with half-open physical token bounds."""
    text, offsets = _offsets(tokenizer, prefix_ids)
    starts = [a for a, _ in offsets]
    ends = [b for _, b in offsets]
    eligible = {int(p) for p in eligible_page_ids if 0 <= int(p) < n_remote}
    units = []

    def emit(start, end, session, turn, role):
        # Always isolate sentences. An overlong single sentence is context-only
        # because its fragments need not be complete assertions.
        content = text[start:end]
        pos, quoted = 0, False
        for split in re.finditer(r"(?<=[.!?])\s+|\n+|\Z", content):
            raw = content[pos:split.start()]
            inside = quoted
            if len(re.findall(r'["“”]', raw)) % 2:
                quoted = not quoted
            a = start + pos + len(raw) - len(raw.lstrip())
            b = start + pos + len(raw.rstrip())
            pos = split.end()
            if b <= a:
                continue
            lo = bisect_right(ends, a)
            hi = bisect_left(starts, b)
            write = not inside and hi - lo <= 64 and _assertion(text[a:b], role)
            for left in range(lo, hi, 64):
                right = min(hi, left + 64)
                part = text[max(a, starts[left]):min(b, ends[right - 1])]
                counts = Counter(t // page_size for t in range(left, right)
                                 if t // page_size in eligible)
                scale = max(counts.values(), default=1)
                units.append(PublicUnit(left, right, session, turn, part, write,
                                        {p: n / scale for p, n in counts.items()}))

    # Commit prose as each paragraph arrives. A later role marker only changes
    # how subsequent lines are grouped, including multiline dialogue turns.
    session, turn, start, role = 0, -1, 0, "prose"
    for line in re.finditer(r"[^\n]+", text):
        marker = _MARKER.match(text, line.start(), line.end())
        if marker is None:
            if role == "prose":
                turn += 1
                emit(line.start(), line.end(), session, turn, role)
                session += 1
            continue
        if role in ("user", "assistant"):
            emit(start, line.start(), session, turn, role)
        turn += 1
        start = marker.end()
        role = marker[1].lower() if marker[1] else None
        if role is None:
            session += 1
    if role in ("user", "assistant"):
        emit(start, len(text), session, turn, role)
    return units


def classify_temporal_role(raw_question: str) -> str:
    text = " ".join(raw_question.lower().split())
    if re.search(r"\b(?:before and after|change from|changed|changes|difference|"
                 r"from .+? to|compar(?:e|ing|ison)|originally\b.*\bnow|both|over time)\b", text):
        return "compare"
    if re.search(r"\b(?:originally|first|initially|initial|original|started)\b", text):
        return "initial"
    if re.search(r"\bas of\b", text):
        return "previous" if re.search(r"\bas of (?:\d|" + _MONTH + r"\b)", text) else "ambiguous"
    if re.search(r"\b(?:previously|previous|prior|before|used to|former(?:ly)?|last time|earlier)\b", text):
        return "previous"
    if re.search(r"\b(?:now|current(?:ly)?|most recent|latest|today|so far|presently|"
                 r"(?:what|where) (?:is|are) my|what['’]s my|where did .+? move|"
                 r"what was my personal best)\b", text):
        return "current"
    return "ambiguous"


_STOP = set("""
    i me my mine we us our ours you your yours he she him her his hers they them their theirs
    it its myself ourselves a an the am is was are were be being been do does did have has had
    what when who which where why how many much that this these those there here at to in on
    of for from as and or but with by about up out into than then also just so still again
    switched switching switch changed changing change updated updating update moved move moving
    now current currently recently recent today actually previously previous formerly former
    used new instead beat reached reach got get latest last prior before first initially originally
    far most presently started corrected replaced replacing
""".split())
_CUE = re.compile(r"\b(?:now|updated|changed|moved|switched|new|actually|instead|beat|"
                  r"reached|currently|so far|recently|replaced|corrected|today)\b", re.I)
_CARDINAL = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
             "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_ORDINAL = ("zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh "
            "twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth").split()
_NUMBERS = {word: n for words in (_CARDINAL, _ORDINAL) for n, word in enumerate(words)}
_NUMBERS.update({word: n * 10 for n, word in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)})
_NUMBERS.update({word: n * 10 for n, word in enumerate(
    "twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth".split(), 2)})
_NUMBERS.update({"hundred": 100, "thousand": 1000, "million": 1000000})
_WORD = "(?:" + "|".join(sorted(_NUMBERS, key=len, reverse=True)) + ")"
_NUM = rf"(?:\d+(?:,\d{{3}})*(?:\.\d+)?(?:st|nd|rd|th)?|{_WORD}(?:[- ]{_WORD})*)"
_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
          r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DURATION = r"(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|mins?|hrs?)"
_VALUE = re.compile(
    rf"(?P<currency>[$€£¥]\s*{_NUM})|"
    rf"\b(?P<date>\d{{1,4}}[-/]\d{{1,2}}[-/]\d{{1,4}}|"
    rf"{_MONTH}\s+(?:\d{{4}}|\d{{1,2}}(?:st|nd|rd|th)?(?:,? \d{{4}})?)|"
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}(?:,? \d{{4}})?)\b|"
    r"\b(?P<time>\d{1,2}:\d\d(?:\s*[ap]\.?m\.?)?|\d{1,2}\s*[ap]\.?m\.?)\b|"
    rf"\b(?P<percentage>{_NUM}\s*(?:%|percent\b))|"
    rf"\b(?P<duration>{_NUM}\s*{_DURATION})\b|"
    rf"\b(?P<number>{_NUM})\b|"
    rf"(?<!\A)\b(?P<name>(?-i:{_NAME}))\b", re.I)


def _number(value):
    if value[0].isdigit():
        numeric = re.sub(r"(?:st|nd|rd|th)$", "", value.replace(",", ""))
        return numeric.rstrip("0").rstrip(".") if "." in numeric else numeric
    total = part = 0
    for word in re.split("[- ]", value):
        n = _NUMBERS[word]
        if n >= 1000:
            total += max(1, part) * n
            part = 0
        elif n == 100:
            part = max(1, part) * n
        else:
            part += n
    return str(total + part)


def _normalize_value(kind, value):
    value = value.lower()
    if kind == "date":
        # Avoid guessing the order of ambiguous purely numeric dates.
        parts = re.findall(r"[a-z]+|\d+", re.sub(r"(?<=\d)(st|nd|rd|th)\b", "", value))
        month = next((p for p in parts if p.isalpha()), None)
        if month:
            months = "jan feb mar apr may jun jul aug sep oct nov dec".split()
            m = months.index(month[:3]) + 1
            digits = [p for p in parts if p.isdigit()]
            year = next((p for p in digits if len(p) == 4), "????")
            day = next((p.zfill(2) for p in digits if len(p) <= 2), "??")
            return f"{year}-{m:02d}-{day}"
        if len(parts) == 3 and len(parts[0]) == 4:
            return "-".join(p.zfill(2) for p in parts)
    if kind == "time":
        hour, minute, suffix = re.fullmatch(
            r"(\d+)(?::(\d\d))?\s*([ap]\.?(?:m)\.?)?", value).groups()
        h = int(hour) if not suffix else int(hour) % 12 + 12 * (suffix[0] == "p")
        return f"{h:02d}:{minute or '00'}"
    if kind in ("currency", "percentage", "duration", "number"):
        unit = re.search(_DURATION + r"$", value) if kind == "duration" else None
        number = re.search(_NUM, value[:unit.start()] if unit else value)[0]
        return ((value[0] if kind == "currency" else "") + _number(number)
                + (" " + unit[0].rstrip("s") if unit else ""))
    return value


def extract_slot_value(text):
    """Mask typed values before computing overlap. Keep units as attribute terms."""
    values = []

    def mask(m):
        kind, value = m.lastgroup, m[0]
        if kind == "name" and (not m.start() or value.lower() in _STOP):
            return value
        values.append((kind, _normalize_value(kind, value)))
        if kind == "duration":
            return " " + re.search(_DURATION + r"$", value, re.I)[0].lower().rstrip("s")
        return " "

    masked = _VALUE.sub(mask, text)
    if not values:
        phrase = re.search(r"(?i)\b(status|state|location|address|live|reside|located|based)\s+"
                           r"(?:(?:is|was|to|now|in|at|changed|updated|currently|recently)\s+)+"
                           r"([a-z]+(?: [a-z]+){0,2})[.!]?$", masked)
        if phrase:
            values.append((phrase[1].lower(), phrase[2].lower()))
            masked = masked[:phrase.start(2)]
    terms = frozenset(re.findall(r"\b[a-z]{2,}\b", masked.lower())) - _STOP
    if len(values) == 1 or (len(values) == 2 and re.search(r"(?i)\bfrom .+ to\b", text)):
        return terms, *values[-1]
    return terms, None, None


def _owner(text):
    possessive = re.search(r"\b([a-z]+)['’]s\b", text, re.I)
    if possessive and possessive[1].lower() not in _STOP:
        return possessive[1].lower()
    person = re.search(r"\b(i|my|mine|we|our|he|his|she|her|they|their|it|its)\b", text, re.I)
    if person:
        return {"my": "i", "mine": "i", "our": "we", "his": "he", "her": "she",
                "their": "they", "its": "it"}.get(person[0].lower(), person[0].lower())
    # Fall back to an explicit subject rather than accepting any two missing
    # owners just because a predicate or a unit of measure is shared.
    return next((term for term in re.findall(r"\b[a-z]{2,}\b", text.lower())
                 if term not in _STOP), None)


def _replacement(old, new, text):
    a, ta, va = old
    b, tb, vb = new
    # A repeated third-person pronoun can suggest context but cannot establish
    # a common referent strongly enough to suppress an earlier assertion.
    if _owner(text) in {"he", "she", "they", "it"}:
        return False
    # A proper name beginning with "New" does not itself signal a transition.
    cue_text = re.sub(r"\bNew\s+(?=[A-Z])", "", text)
    if not ta or ta != tb or va == vb or not _CUE.search(cue_text):
        return False
    if re.search(r"(?i)\b(?:same|again|still|also|another|unchanged|additional|too)\b", text):
        return False
    # Different attribute qualifiers on both sides can denote complementary facts.
    if (a - b) and (b - a):
        return False
    if ta == "currency" and va[0] != vb[0]:
        return False
    if ta == "duration" and va.split()[-1] != vb.split()[-1]:
        return False
    return True


def _jaccard(a, b, df, n):
    common = a & b
    if not common:
        return 0.

    def weight(terms):
        return math.fsum(1. + math.log((1 + n) / (1 + df[t])) for t in terms)

    return weight(common) / weight(a | b)


def _vectors(tensor):
    return F.normalize(tensor.detach().float().cpu(), dim=-1, eps=1e-6).numpy()


def _similarity(layers, vectors, indices):
    # Only rows in a tile are gathered, even for a long history of assertions.
    dots = [np.einsum("ij,j->i", block[indices], v)
            for block, v in zip(layers, vectors)]
    return np.clip(.5 + .25 * (dots[0] + dots[1]), 0., 1.)


def _unambiguous(candidates):
    return (candidates and candidates[0][0] >= .65 and
            (len(candidates) == 1 or candidates[0][0] - candidates[1][0] >= .05))


def _writes(units, valid, layers, trace):
    """Causal writer. Yield proposals at the current cut, before continuing.

    A slot is identified by its first assertion. Its predecessor pointer moves
    only on a distinct value. Repeated mentions do not compete for the margin.
    """
    df, writable = Counter(), []
    visible = 0
    slots, identities, versions, facts, owners = {}, {}, {}, [], []
    for j, unit in enumerate(units):
        fact = extract_slot_value(unit.text)
        facts.append(fact)
        owners.append(_owner(unit.text))
        if valid[j]:
            visible += 1
            df.update(fact[0])
        if not valid[j] or not unit.can_write:
            if trace is not None:
                trace.append(dict(initial=None, previous=None, latest=None, proposal=[]))
            continue

        # Keep the highest-scoring mention of each antecedent slot. Break
        # exact ties in favor of the more recent mention, never by a label.
        best = {}
        for start in range(0, len(writable), 64):
            tile = writable[start:start + 64]
            cosines = _similarity(layers, [layer[j] for layer in layers], tile)
            for i, c in zip(tile, cosines):
                if units[i].session_idx >= unit.session_idx or not (facts[i][0] & fact[0]):
                    continue
                if not owners[i] or owners[i] != owners[j]:
                    continue
                s = .55 * float(c) + .45 * _jaccard(facts[i][0], fact[0], df, visible)
                key = slots[i]
                if key not in best or (s, i) > best[key][:2]:
                    initial, prev, latest = versions[key]
                    # If j reaffirms the last value, its predecessor survives.
                    if fact[1] and facts[latest][1:] != fact[1:]:
                        prev = latest
                    best[key] = (s, i, initial, prev, latest)
        proposals = sorted(best.values(), reverse=True)[:4]
        identity = (owners[j], fact[0])
        if fact[0] and identity in identities:
            # Repetitions within one session share a slot too, even though they
            # are never proposed as a cross-session revision of each other.
            initial, previous, latest = versions[identities[identity]]
            if fact[1] and facts[latest][1:] != fact[1:]:
                previous = latest
        elif _unambiguous(proposals):
            _, _, initial, previous, _ = proposals[0]
        else:
            initial, previous = j, None
        slots[j] = initial
        identities[identity] = initial
        versions[initial] = (initial, previous, j)
        if trace is not None:
            trace.append(dict(initial=initial, previous=previous, latest=j, proposal=proposals))
        yield j, proposals, len(writable), df, visible, facts
        writable.append(j)


def detect_revision(doc: PublicDocInput, qpass: PublicQuestionFeatures | None = None, *,
                    trace: list | None = None) -> Detection:
    """Select one pair. Only the read side consumes the question."""
    role = classify_temporal_role(doc.raw_question)
    features = qpass if qpass is not None else doc
    if not doc.units or doc.unit_l12 is None or features.q_l12 is None:
        return Detection(role)
    units = doc.units
    valid = [True] * len(units) if doc.unit_valid is None else doc.unit_valid.tolist()
    x, q = _vectors(doc.unit_l12), _vectors(features.q_l12)
    deeper = doc.unit_l20 is not None and features.q_l20 is not None
    layers = (x, _vectors(doc.unit_l20) if deeper else x)
    query = (q, _vectors(features.q_l20) if deeper else q)
    if any(layer.shape[0] != len(units) for layer in layers) or len(valid) != len(units):
        raise ValueError("mismatched public unit summaries")
    question_terms = extract_slot_value(doc.raw_question)[0]
    qcos = _similarity(layers, query, slice(None))
    scans, winner = 0, None
    for j, proposals, count, df, visible, facts in _writes(units, valid, layers, trace):
        scans += count

        def relevance(i):
            return .6 * float(qcos[i]) + .4 * _jaccard(question_terms, facts[i][0], df, visible)

        rj = relevance(j)
        if rj < .35:
            continue
        candidates = [proposal for proposal in proposals if relevance(proposal[1]) >= .35]
        if not _unambiguous(candidates):
            continue
        s, i, initial, prev, latest = candidates[0]
        r = min(relevance(i), rj)
        change = (facts[latest][1:] != facts[j][1:] and
                  _replacement(facts[i], facts[j], units[j].text))
        if winner is None or s * r >= winner[0]:
            winner = (s * r, s, r, i, j, initial, prev, change)
    if winner is None:
        return Detection(role, scan_count=scans)
    _, s, r, i, j, initial, prev, change = winner
    g = min(1., max(0., (s - .65) / .25)) * min(1., max(0., (r - .35) / .25)) * int(change)
    return Detection(role, True, g, scans, i, j, initial, prev,
                     units[i].page_weights, units[j].page_weights, s, r, change)


def _native(raw_importance, ids, top_k):
    """Use the original Snap topk kernel and dimensions, including on ties."""
    k = min(top_k, ids.numel())
    return {layer: ids[raw.index_select(-1, ids).topk(k).indices].unsqueeze(2)
            for layer, raw in raw_importance.items()}


def _checked(result, raw, eligible, top_k):
    k = min(top_k, eligible.numel())
    if result.keys() != raw.keys() or any(
            p.shape != (1, raw[i].size(1), 1, k) for i, p in result.items()):
        raise ValueError("invalid static slate shape")
    ordered = torch.stack(list(result.values())).sort(-1).values
    if (ordered[..., 1:] == ordered[..., :-1]).any() or not torch.isin(ordered, eligible).all():
        raise ValueError("duplicate or ineligible page")
    return result


def _attenuate(raw, ids, old, new, g):
    scores = torch.log(raw + 1e-12)
    for page, w in old.items():
        if page not in new:
            scores -= (ids == page) * (math.log(4.) * g * w)
    return scores


def build_arm_A_pages(raw_importance, eligible_ids, top_k, detection) -> dict[int, Tensor]:
    device = next(iter(raw_importance.values())).device
    ids = torch.as_tensor(eligible_ids, dtype=torch.long, device=device)
    if (not detection.activated or detection.g <= 0 or detection.role != "current"
            or not detection.old_page_weights.keys() - detection.new_page_weights.keys()):
        return _checked(_native(raw_importance, ids, top_k), raw_importance, ids, top_k)
    raw = torch.stack(list(raw_importance.values())).index_select(-1, ids)
    adjusted = _attenuate(raw, ids, detection.old_page_weights,
                          detection.new_page_weights, detection.g)
    selected = ids[adjusted.topk(min(top_k, ids.numel())).indices].unsqueeze(-2)
    return _checked(dict(zip(raw_importance, selected.unbind())), raw_importance, ids, top_k)


def _targets(detection, units, mode):
    old, new = detection.old_unit, detection.new_unit
    if detection.role == "initial" and detection.initial_unit is not None:
        old = detection.initial_unit
    if detection.role == "previous" and detection.prev_distinct_unit is not None:
        old = detection.prev_distinct_unit
    if mode == "RX":
        old, new = new, old
    historical = detection.role in ("initial", "previous")
    split = (2, 2) if mode == "RC" or detection.role in ("compare", "ambiguous") else (3, 1)
    return (units[old], units[new], split) if historical else (units[new], units[old], split)


def _context(unit, units, device):
    # Only a witness or a page at most two positions away can enter the bundle.
    anchor = set(unit.page_weights)
    vicinity = {p + d for p in anchor for d in (-2, -1, 1, 2)}
    same, adjacent = set(), set()
    for other in units:
        if other.session_idx == unit.session_idx:
            pages = vicinity.intersection(other.page_weights)
            same.update(pages)
            if abs(other.turn_idx - unit.turn_idx) == 1:
                adjacent.update(pages)
    return tuple(torch.tensor(sorted(s), device=device, dtype=torch.long)
                 for s in (anchor, same, adjacent))


def _member(pages, options):
    return (pages.unsqueeze(-1) == options).any(-1)


def _bundle(pages, raw, valid, k, contexts, split, native, stats=None):
    """Vectorized across heads. The candidate axis can be a reached leaf list."""
    if not k:
        return pages[..., :0]
    chosen = torch.zeros_like(valid)
    raw_rank = raw.argsort(-1).argsort(-1)
    neighbors = []
    for anchor, same, adjacent in contexts:
        match = _member(pages, anchor) & valid
        found = match.any(-1, keepdim=True)
        if stats is not None and anchor.numel():
            stats["n_anchor_checks"] += found.numel()
            stats["n_anchors_pruned"] += (~found).sum()
        winner = raw.masked_fill(~match, -torch.inf).argmax(-1, keepdim=True)
        witness = pages.gather(-1, winner)
        chosen |= (pages == witness) & found & (chosen.sum(-1, keepdim=True) < k)
        distance = (pages - witness).abs()
        mask = valid & found & _member(pages, same) & (distance >= 1) & (distance <= 2)
        priority = 2 * (distance == 1).long() + _member(pages, adjacent).long()
        neighbors.append((priority * raw.size(-1) + raw_rank).masked_fill(~mask, -1))

    # Deduplicate before charging, then transfer any unused quota across sides.
    budget = (chosen.sum(-1, keepdim=True) + 4).clamp_max(k)

    def reserve(rank, count):
        count = min(count, k)
        values, index = rank.masked_fill(chosen, -1).topk(count)
        left = budget - chosen.sum(-1, keepdim=True)
        take = (values >= 0) & (torch.arange(count, device=pages.device) < left)
        chosen.logical_or_(torch.zeros_like(chosen).scatter_(-1, index, take))

    for scores, quota in zip(neighbors, split):
        reserve(scores, quota)
    reserve(torch.maximum(*neighbors), 4)
    # Infinite priority protects the selected witnesses and neighbors. Every
    # other slot uses the native (optionally attenuated) per-head ranking.
    order = native.masked_fill(~valid, -torch.inf).masked_fill(chosen, torch.inf).topk(k).indices
    return pages.gather(-1, order).masked_fill(~valid.gather(-1, order), -1)


def build_arm_D_pages(raw_importance, eligible_ids, top_k, detection, units, mode="RD") -> dict[int, Tensor]:
    if mode not in ("RD", "D", "RC", "RX"):
        raise ValueError(f"unknown context mode {mode}")
    device = next(iter(raw_importance.values())).device
    ids = torch.as_tensor(eligible_ids, dtype=torch.long, device=device)
    if not detection.activated:
        return _checked(_native(raw_importance, ids, top_k), raw_importance, ids, top_k)
    first, second, split = _targets(detection, units, mode)
    contexts = [_context(unit, units, device) for unit in (first, second)]
    raw = torch.stack(list(raw_importance.values())).index_select(-1, ids)
    native = raw
    if mode != "RC" and detection.role == "current" and detection.g > 0:
        native = _attenuate(raw, ids, second.page_weights, first.page_weights, detection.g)
    pages = ids.expand_as(raw)
    selected = _bundle(pages, raw, torch.ones_like(pages, dtype=torch.bool), min(top_k, ids.numel()),
                       contexts, split, native).unsqueeze(-2)
    return _checked(dict(zip(raw_importance, selected.unbind())), raw_importance, ids, top_k)


def make_qd_leaf_rerank_fn(detection, units, top_k):
    """Return an item-local leaf callback. Keep the original Quest fill scores."""
    stats = {"n_anchor_checks": 0, "n_anchors_pruned": 0}
    contexts = None

    def rerank_fn(layer_idx, leaf_pages, leaf_scores, valid_mask):
        nonlocal contexts
        k = min(top_k, leaf_pages.size(-1))
        if not detection.activated or not k:
            order = leaf_scores.masked_fill(~valid_mask, -torch.inf).topk(k).indices
            return leaf_pages.gather(-1, order).masked_fill(~valid_mask.gather(-1, order), -1)
        a, b, split = _targets(detection, units, "D")
        if contexts is None:
            contexts = [_context(u, units, leaf_pages.device) for u in (a, b)]
        return _bundle(leaf_pages, leaf_scores, valid_mask, k, contexts, split, leaf_scores, stats)

    return rerank_fn, stats
