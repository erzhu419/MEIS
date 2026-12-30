"""Paired, causal MEIS v3 token benchmarks.

Only pass BenchmarkBatch.public to a model. Query prompts end at cut - 1.
A binding commits on its last token. Private bytes are raw reader evidence:
redact the entire private band before producing any contextual features.
All random draws are local to a scene, on the host, independent of torch RNG.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import blake2s
from random import Random
from typing import Any

import torch
from torch import Tensor

from .interface import Config, PublicBatch

REGIMES = ("r1", "r2", "r3", "r4", "r5")
_SLICES = {
    "r1": ("calm_macro", "calm_detail", "dense_macro", "dense_detail"),
    "r2": ("reinstatement", "aba_and_abc", "quoted_vs_binding", "sustained_vs_isolated"),
    "r3": ("B", "E", "D", "F"),
    "r4": ("root", "mid", "leaf"),
    "r5": ("exception_only", "base_premise", "empty_to_first_exception", "delete_last"),
}

# MOD_A is operative. MOD_B, HYPOTHETICAL and REJECTED are non-operative.
(PAD, REC_OPEN, REC_CLOSE, SEP, BIND_OPEN, BIND_CLOSE, MOD_A, MOD_B,
 QUERY_OPEN, QUERY_CLOSE, LIVE_REF, COPY_SNAP, REVOKED, REINSTATE,
 GOAL_0, GOAL_1, GOAL_2, EXCEP_OPEN, EXCEP_CLOSE, HYPOTHETICAL, REJECTED,
 OBSERVE, CALIBRATE, ROOT, MID, MACRO, DETAIL, LOCAL, BASE, SHARED) = range(30)
CALM = 32       # 16 boilerplate tokens
ENTITY = 48     # 64 names
REL = 112       # 16 relations / role indices
VALUE = 128     # 64 public values
NIBBLE = 192    # 16 high and 16 low nibble tokens for small vocabularies
BYTE = 256      # 256 direct byte tokens at the default vocabulary size

_PREFERENCES = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.), (1/3, 1/3, 1/3))
_HELD_OUT = ((.6, .3, .1), (.1, .6, .3), (.3, .1, .6))
_MISSING = (-1, -1)


@dataclass(frozen=True)
class Targets:
    regime: str
    answers: Tensor        # [N,Q,A], -100 outside slot_mask
    slot_mask: Tensor      # [N,Q,A]
    is_public: Tensor      # [N,Q]
    gold_pages: Tensor     # [N,Q], private payload page or -1 for scalars
    accept_spans: Tensor   # [N,Q,M,2], half-open evidence spans, -1 padding
    event_labels: Tensor   # [N,T], committed revisions only
    slice_id: Tensor       # [N,Q]
    meta: dict[str, Any]


@dataclass(frozen=True)
class BenchmarkBatch:
    public: PublicBatch
    targets: Targets


def payload_mask(tokens: Tensor) -> Tensor:
    """Mask to apply before contextualization for either native encoding."""
    return tokens >= NIBBLE


def _bytes(rng: Random) -> tuple[int, ...]:
    return tuple(rng.randrange(256) for _ in range(4))


def _encode(data: tuple[int, ...], cfg: Config) -> list[int]:
    if cfg.vocab_size >= BYTE + 256:
        return [BYTE + x for x in data]
    return [token for x in data for token in (NIBBLE + x // 16, NIBBLE + 16 + x % 16)]


def _different(rng: Random, old: int, size: int = 64) -> int:
    return (old + rng.randrange(1, size)) % size


def _names(rng: Random, count: int) -> list[int]:
    return rng.sample(range(ENTITY, REL), count)


def _cell(cfg: Config, length: int) -> int:
    """Reserve an aligned record with room for a key, payload and terminator."""
    p = cfg.page
    width = 4 if cfg.vocab_size >= BYTE + 256 else 8
    if p < width or p > length // 2:
        raise ValueError("need room for a complete payload page and a subsequent query")
    if p >= 16:
        # Allow several short records per large page in the 256-token fixture.
        if length < 16 * p:
            # An unaligned record may need up to width - 1 extra tokens.
            return 16 if p % 16 == 0 else max(16, 2 * width + 6)
        return p
    size = p + width + 2 if 5 + width > p else 16
    return ((max(16, size) + p - 1) // p) * p


def _archive_limit(length: int, page: int) -> int:
    """Leave 24 tokens for the longest alias + prompts, round down to a page."""
    return (length - 24) // page * page


@dataclass(frozen=True)
class _Query:
    cut: int
    slice_id: int
    answer: tuple[int, ...]
    span: tuple[int, int] = _MISSING
    goal: int = 0
    roles: tuple[tuple[int, int], ...] = ()

    @property
    def is_public(self) -> bool:
        return len(self.answer) == 1

    @property
    def accept_spans(self) -> tuple[tuple[int, int], ...]:
        if not self.roles:
            return (self.span,)
        # Left-pack public evidence. Private supervision stays byte-exact.
        spans = tuple(s for s in self.roles if s != _MISSING) if self.is_public else (self.span,)
        return spans + (_MISSING,) * (len(self.roles) - len(spans))


@dataclass
class _Row:
    tokens: list[int]
    pos: int = 0
    archive_end: int = 0
    events: list[int] = field(default_factory=list)
    queries: list[_Query] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    preference: tuple[float, ...] = _PREFERENCES[-1]

    def fork(self) -> _Row:
        return _Row(self.tokens.copy(), self.pos, self.archive_end, self.events.copy(),
                    self.queries.copy(), self.meta.copy(), self.preference)

    def put(self, *tokens: int, edit: bool = False) -> None:
        end = self.pos + len(tokens)
        if self.pos < 0 or end > len(self.tokens):
            raise ValueError("record does not fit in the episode")
        self.tokens[self.pos:end] = tokens
        self.pos = end
        if edit:
            self.events.append(end - 1)

    def ask(self, key: tuple[int, ...], sid: int, answer: int | tuple[int, ...],
            span: tuple[int, int] = _MISSING, *, roles: tuple[tuple[int, int], ...] = ()) -> None:
        self.put(QUERY_OPEN, *key, QUERY_CLOSE)
        values = (answer,) if isinstance(answer, int) else answer
        self.queries.append(_Query(self.pos, sid, values, span, roles=roles))


@dataclass(frozen=True)
class _Fact:
    key: tuple[int, ...]
    value: int | tuple[int, ...]
    span: tuple[int, int] = _MISSING


def _fact(row: _Row, cfg: Config, rng: Random, key: tuple[int, ...], private: bool) -> _Fact:
    """Write a uniquely addressable fact, keeping all four bytes in one leaf."""
    if not private:
        value = rng.randrange(64)
        row.put(REC_OPEN, *key, MACRO, VALUE + value, REC_CLOSE)
        return _Fact(key, value)
    data = _bytes(rng)
    encoded = _encode(data, cfg)
    start = row.pos + len(key) + 2
    if start % cfg.page + len(encoded) > cfg.page:
        row.pos += cfg.page - start % cfg.page
    row.put(REC_OPEN, *key, DETAIL)
    start = row.pos
    row.put(*encoded, REC_CLOSE)
    return _Fact(key, data, (start, start + len(encoded)))


def _alias_pair(row: _Row, rng: Random, probes: list[_Fact], changed: int,
                alternate: _Fact, order: list[int] | None = None) -> list[_Row]:
    """A quoted vs operative alias redirects one request to a sibling by name."""
    if order is None:
        order = rng.sample(range(len(probes)), len(probes))
    pair = []
    for active in (False, True):
        out = row.fork()
        out.put(BIND_OPEN, MOD_A if active else MOD_B, *probes[changed].key, SEP,
                *alternate.key, BIND_CLOSE, edit=active)
        for sid in order:
            fact = alternate if active and sid == changed else probes[sid]
            out.ask(probes[sid].key, sid, fact.value, fact.span)
        pair.append(out)
    return pair


def _r1(row: _Row, rng: Random, cfg: Config) -> list[_Row]:
    cell = _cell(cfg, len(row.tokens))
    row.archive_end = _archive_limit(len(row.tokens), cfg.page)
    count = row.archive_end // cell
    dense_count = max(2, round(.15 * count))
    # Stratify 2-6 page bursts over the archive, with random placement in each stratum.
    runs = max(1, round(dense_count / 4))
    dense = set()
    for i in range(runs):
        width = dense_count // runs + (i < dense_count % runs)
        start = rng.randint(i * count // runs, (i + 1) * count // runs - width)
        dense.update(range(start, start + width))
    calm = sorted(set(range(count)) - dense)
    # Keep most calm pages pure boilerplate. Both regions contain both kinds
    # of facts, with the same distributions over keys, values and requests.
    groups = (rng.sample(calm, min(len(calm), max(4, dense_count))), sorted(dense))
    addresses = iter(rng.sample(range(64 * 16), sum(map(len, groups))))
    facts: list[list[_Fact]] = [[], [], [], []]
    for region, cells in enumerate(groups):
        rng.shuffle(cells)
        for i, index in enumerate(cells):
            row.pos = index * cell
            if region:
                end = row.pos + cell
                row.tokens[row.pos:end] = rng.choices(range(ENTITY, NIBBLE), k=cell)
                opening, closing = rng.choice(((BIND_OPEN, BIND_CLOSE), (EXCEP_OPEN, EXCEP_CLOSE)))
                row.put(opening)
            address = next(addresses)
            key = (ENTITY + address // 16, REL + address % 16)
            fact = _fact(row, cfg, rng, key, private=bool(i % 2))
            facts[2 * region + i % 2].append(fact)
            if region:
                row.put(closing)
    row.meta["dense_spans"] = [(i * cell, (i + 1) * cell) for i in sorted(dense)]
    row.pos = row.archive_end
    changed = rng.choice([s for s, group in enumerate(facts) if len(group) > 1])
    return _alias_pair(row, rng, [g[0] for g in facts], changed, facts[changed][1])


def _r1_early_stop(row: _Row, rng: Random, cfg: Config) -> list[_Row]:
    """Only the repeated public records admit a multi-page summary as evidence."""
    page = cfg.page
    if page < 8:
        raise ValueError("r1 early_stop requires at least 8 tokens per page")
    row.archive_end = _archive_limit(len(row.tokens), page)
    total_pages = row.archive_end // page
    # Keep the same scale at 4K and 16K. Short fixtures need eight regions
    # with at least one binary merge apiece.
    region_pages = 16 if total_pages >= 64 else 1 << max(1, (total_pages // 8).bit_length() - 1)
    num_regions = total_pages // region_pages
    if num_regions < 8:
        raise ValueError("r1 early_stop requires at least 8 aligned multi-page regions")

    # Restart the same boilerplate on each page, including odd page sizes.
    row.tokens[:row.archive_end] = row.tokens[:page] * total_pages
    regions = rng.sample(range(num_regions), 8)
    addresses = rng.sample(range(64 * 16), 8)
    values = iter(rng.sample(range(64), 6))  # four answers and two distinct defaults
    private_values = set()
    dense = []
    facts: list[list[_Fact]] = [[], [], [], []]
    for i, (region, address) in enumerate(zip(regions, addresses)):
        sid = i // 2
        key = (ENTITY + address // 16, REL + address % 16)
        start = region * region_pages
        end = start + region_pages
        if sid >= 2:
            dense.extend((p * page, (p + 1) * page) for p in range(start, end))
            row.tokens[start * page:end * page] = rng.choices(range(ENTITY, NIBBLE), k=region_pages * page)
        if sid in (0, 2):
            value = next(values)
            default = value if sid == 0 else next(values)
            # On a two-page fixture the exception has no majority contrast.
            # Do not leak its position through an extra marker or the prompt.
            target = rng.randrange(start, end) if sid == 2 else start
            for p in range(start, end):
                row.pos = p * page
                row.put(REC_OPEN, *key, MACRO, VALUE + (value if p == target else default), REC_CLOSE)
            span = (start * page, end * page) if sid == 0 else (target * page, (target + 1) * page)
            fact = _Fact(key, value, span)
        else:
            data = _bytes(rng)
            while data in private_values:
                data = _bytes(rng)
            private_values.add(data)
            encoded = _encode(data, cfg)
            # On tiny pages the header or terminator may straddle a boundary.
            # Keep the payload on one page and the whole record in its region.
            width = len(encoded)
            first = start + (page < width + 4)
            limit = end - (page == width)
            if first >= limit:
                raise ValueError("r1 early_stop needs room around the encoded payload page")
            p = rng.randrange(first, limit)
            lo = min(p * page + 4, (p + 1) * page - width, end * page - width - 1)
            row.pos = lo - 4
            row.put(REC_OPEN, *key, DETAIL, *encoded, REC_CLOSE)
            fact = _Fact(key, data, (lo, lo + width))
        facts[sid].append(fact)

    row.meta["dense_spans"] = sorted(dense)
    row.pos = row.archive_end
    changed = rng.randrange(4)
    return _alias_pair(row, rng, [g[0] for g in facts], changed, facts[changed][1])


def _r2(row: _Row, rng: Random, cfg: Config, first_cut: int | None = None) -> list[_Row]:
    length = len(row.tokens)
    cell = _cell(cfg, length)
    a, b, flip, quoted, shift, collateral, *local = _names(rng, 14)
    archive = {}
    for i, name in enumerate(rng.sample([a, b], 2)):
        row.pos = i * cell
        archive[name] = _fact(row, cfg, rng, (name,), True)
    private = archive[a]
    row.pos = 2 * cell
    common, x, old_quote, old_shift, stable = (rng.randrange(64) for _ in range(5))
    for key, value in zip((SHARED, flip, quoted, shift, collateral),
                          (common, x, old_quote, old_shift, stable)):
        row.put(REC_OPEN, key, VALUE + value, REC_CLOSE)
    state = {k: rng.randrange(64) for k in local}
    for key, value in state.items():
        row.put(REC_OPEN, key, VALUE + value, REC_CLOSE)
    row.put(BIND_OPEN, a, BIND_CLOSE)
    row.archive_end = row.pos

    row.put(BIND_OPEN, b, BIND_CLOSE, edit=True)
    # Keep a long noisy run between rule changes and probes, with enough room
    # at the end for the two closely spaced global flips and a calm insertion.
    churn = min(200, (length - row.pos - 83) // 3)
    new_common = _different(rng, common)
    updated = set()
    for i in range(churn):
        if i == churn // 2:
            row.put(MOD_A, SHARED, VALUE + new_common, edit=True)
        k = rng.choice(local)
        updated.add(k)
        state[k] = _different(rng, state[k])
        row.put(MOD_A, k, VALUE + state[k], edit=True)
    probe = rng.choice(sorted(updated))
    row.meta["churn_count"] = churn
    tail = 15 + 6 + 12 + 9  # flip triad, matched cue, observations, repeat/local/control
    room = length - row.pos - 9 - tail
    row.pos += rng.randrange(room // 2 + 1)
    if first_cut is not None:
        # The three-token reinstatement and first prompt occupy six tokens.
        row.pos = first_cut - 6
    row.put(REINSTATE, a, BIND_CLOSE, edit=True)
    row.ask((DETAIL,), 0, private.value, private.span)
    row.ask((SHARED,), 0, new_common)
    if cfg.page >= 15 and row.pos % cfg.page + 15 > cfg.page:
        skip = cfg.page - row.pos % cfg.page
        if row.pos + skip + tail < length:
            row.pos += skip

    y, z = rng.sample([v for v in range(64) if v != x], 2)
    row.ask((flip,), 1, x)
    row.put(MOD_A, flip, VALUE + y, edit=True)
    row.ask((flip,), 1, y)
    new_quote = _different(rng, old_quote)
    new_shift = _different(rng, old_shift)
    foil = rng.choice((MOD_B, HYPOTHETICAL, REJECTED))
    binding, sustained = rng.randrange(2), rng.randrange(2)
    pair = []
    for side, final in enumerate((x, z)):
        out = row.fork()
        out.meta.update(is_aba=side == 0, binding=side == binding, sustained=side == sustained)
        out.put(MOD_A, flip, VALUE + final, edit=True)
        out.ask((flip,), 1, final)
        out.put(MOD_A if side == binding else foil, quoted, VALUE + new_quote, edit=side == binding)
        out.ask((quoted,), 2, new_quote if side == binding else old_quote)
        # Only three consecutive observations of a new value commit a change.
        result = new_shift if side == sustained else old_shift
        for i in range(3):
            # Both histories end with the same spike. The isolated case has
            # no run of three, so copying the latest observation fails.
            out.put(OBSERVE, shift, VALUE + (result if i == 1 else new_shift),
                    edit=i == 2 and side == sustained)
        out.ask((shift,), 3, result)
        out.pos = length - 9
        out.ask((shift,), 3, result)
        out.ask((probe,), 3, state[probe])
        out.ask((collateral,), 3, stable)
        pair.append(out)
    return pair


def _coord(x: int) -> int:
    # The worst absolute magnitude after each of three hops is 6, 14, 30.
    if not -30 <= x <= 30:
        raise ValueError("affine coordinate out of range")
    return x + 30


def _vector(values: list[int]) -> list[int]:
    return [VALUE + _coord(v) for v in values]


@dataclass(frozen=True)
class _Affine:
    perm: list[int]
    scale: list[int]
    offset: list[int]

    def apply(self, x: list[int], residual: list[int]) -> list[int]:
        return [self.scale[i] * x[j] + self.offset[i] + residual[i]
                for i, j in enumerate(self.perm)]


def _map(rng: Random, rank: int, ood: bool, dev: bool | None = None) -> _Affine:
    # Partition *combinations*, allowing every individual factor in training.
    # rank is the physical order of the recipient among the five archive blocks.
    while True:
        perm = rng.sample(range(4), 4)
        scale = rng.choices((-2, -1, 1, 2), k=4)
        bucket = rank + sum((i + 1) * (p + 2 * s) for i, (p, s) in enumerate(zip(perm, scale)))
        if (bucket % 5 == 0) != ood:
            continue
        if dev is not None:
            # Split the held-out bucket by tuple, independent of scene, length
            # and seed. Native test/ood retain the full original bucket.
            key = bytes([*perm, *(s + 2 for s in scale), rank])
            if (blake2s(key, digest_size=1).digest()[0] < 128) != dev:
                continue
        return _Affine(perm, scale, rng.choices((-1, 0, 1), k=4))


def _edge_records(rng: Random, src: int, dst: int, link: _Affine, residual: list[int],
                  initial: list[int], edited_role: int) -> list[int]:
    # A block names both endpoints, then gives the local residual separately
    # from seven raw x|y records. No permutation or scale labels in the stream.
    # At least one unchanged coordinate must differ even after a perturbation.
    # This excludes all queried worlds without inspecting future edits.
    def distance(point: list[int]) -> int:
        return sum(point[i] != initial[i] for i in range(4) if i != edited_role)

    base = rng.choices((-1, 0, 1), k=4)
    while distance(base) < 2:
        base = rng.choices((-1, 0, 1), k=4)
    support = [base]
    for i in range(4):
        point = base.copy()
        point[i] += rng.choice((-1, 1))
        support.append(point)
    # Distinct cube corners cannot coincide with base or any single perturbation.
    corners = [[2 if mask & (1 << i) else -2 for i in range(4)] for mask in range(16)]
    anchors = rng.sample([v for v in corners if distance(v)], 2)
    records = [(*_vector(x), SEP if x in support else CALIBRATE,
                *_vector(link.apply(x, [0] * 4))) for x in support + anchors]
    rng.shuffle(records)
    tokens = [BIND_OPEN, src, dst, *_vector(residual)]
    for record in records:
        tokens.extend(record)
    return [*tokens, BIND_CLOSE]


def _compact_link(src: int, dst: int, link: _Affine, residual: list[int],
                  steps: list[int], *, contradictory: bool = False) -> tuple[list[int], list[int]]:
    """Two outputs identify a signed permutation. Reserve a third for validation."""
    y0 = link.apply([7] * 4, [0] * 4)
    y1 = link.apply([7 + step for step in steps], [0] * 4)
    y2 = link.apply([-7] * 4, [0] * 4)
    assert max(map(abs, y1)) <= 29  # 2 * (7 + 7) + 1, excluding the residual
    if contradictory:
        y2[0] = -y2[0]  # nonzero for every allowed scale and offset
    edge = [BIND_OPEN, src, dst, *_vector(residual), *_vector(y0), *_vector(y1), BIND_CLOSE]
    return edge, [src, dst, *_vector(y2)]


def _r3(row: _Row, rng: Random, cfg: Config, ood: bool, *, compact: bool = False,
        dev: bool | None = None, phase: str | None = None) -> list[_Row]:
    a, b, e, d, f, c = _names(rng, 6)
    order = rng.sample([a, b, e, d, f], 5)
    ranks = [order.index(b), order.index(e)]
    ab, be = (_map(rng, rank, ood, dev) for rank in ranks)
    x, unrelated, fallback = (rng.choices(range(-2, 3), k=4) for _ in range(3))
    rb, re = (rng.choices((-1, 0, 1), k=4) for _ in range(2))
    # Follow one randomly requested E role back through both permutations.
    ie = rng.randrange(4)
    ib = be.perm[ie]
    ia = ab.perm[ib]
    roles = [ib, ie, rng.randrange(4), rng.randrange(4)]
    b0 = ab.apply(x, rb)
    # Reserve the full crossed tail so all phases can use identical archives.
    tail = 6 + 12 * 4 + 3 * 4 + 6 + 2
    evidence = {}
    if compact:
        # Rank the same five branches as native. Scatter the two witness
        # packets and two competing proposals independently of those ranks.
        pages = (len(row.tokens) - tail) // cfg.page
        if pages < 9:
            raise ValueError("compact R3 needs nine archive pages and room for the crossed edits")
        slots = rng.sample(range(pages), 9)
        starts = dict(zip(order, sorted(i * cfg.page for i in slots[:5])))
        witness, ef_pos, fa_pos, decoy = (i * cfg.page for i in slots[5:])
        steps = rng.sample([1, 3, 5, 7], 4)

        def put_page(start: int, tokens: list[int]) -> tuple[int, int]:
            assert len(tokens) <= 16
            row.pos = start
            row.put(*tokens, *([PAD] * (16 - len(tokens))))
            return start, start + 16

        edge_b, wb = _compact_link(a, b, ab, rb, steps)
        edge_e, we = _compact_link(b, e, be, re, steps)
        source = put_page(starts[a], [REC_OPEN, a, *_vector(x), CALIBRATE, *_vector(steps), REC_CLOSE])
        link_b = put_page(starts[b], edge_b)
        link_e = put_page(starts[e], edge_e)
        check = put_page(witness, [CALIBRATE, *wb, *we, BIND_CLOSE])
        control = put_page(starts[d], [REC_OPEN, d, *_vector(unrelated), REC_CLOSE])
        default = put_page(starts[f], [REC_OPEN, f, a, *_vector(fallback), REC_CLOSE])

        # Mirror the true packet with E -> F -> A. Both maps fit their two
        # calibration outputs but fail at the held-out input, even before revoke.
        fake = []
        for src, dst, start in ((e, f, ef_pos), (f, a, fa_pos)):
            link = _map(rng, order.index(dst), ood, dev)
            edge, invalid = _compact_link(src, dst, link, rng.choices((-1, 0, 1), k=4),
                                          steps, contradictory=True)
            put_page(start, edge)
            fake.extend(invalid)
        put_page(decoy, [CALIBRATE, *fake, BIND_CLOSE])
        row.pos = pages * cfg.page
        # Fixed role order: A, AB, BE, then validation or the control's own page.
        evidence = {
            b: (source, link_b, _MISSING, check),
            e: (source, link_b, link_e, check),
            d: (_MISSING, _MISSING, _MISSING, control),
            f: (_MISSING, _MISSING, _MISSING, default),
            a: (source, _MISSING, _MISSING, _MISSING),
        }
    else:
        # F borrows A's name and proposes another hop from E. Contradictory
        # measurements at the same input require its independent local default.
        witness = rng.randint(-2, 2)
        y = rng.randint(-4, 4)
        blocks = {
            a: [REC_OPEN, a, *_vector(x), REC_CLOSE],
            b: _edge_records(rng, a, b, ab, rb, x, ia),
            e: _edge_records(rng, b, e, be, re, b0, ib),
            d: [REC_OPEN, d, *_vector(unrelated), REC_CLOSE],
            f: [REC_OPEN, f, a, *_vector(fallback), REC_CLOSE,
                BIND_OPEN, e, f, REL + roles[3], *_vector([witness]), SEP, *_vector([y]),
                *_vector([witness]), CALIBRATE, *_vector([y + rng.choice((-3, 3))]), BIND_CLOSE],
        }
        spare = len(row.tokens) - sum(map(len, blocks.values())) - tail
        pages, jitter = divmod(spare, cfg.page)
        gaps = [0] * 6
        for j in rng.choices(range(6), weights=[1, 4, 4, 4, 4, 4], k=pages):
            gaps[j] += cfg.page
        gaps[rng.randrange(6)] += jitter
        starts = {}
        for j, name in enumerate(order):
            row.pos += gaps[j]
            starts[name] = row.pos
            row.put(*blocks[name])
        row.pos += gaps[-1]
    row.archive_end = row.pos
    row.meta.update(branch_ids=[a, b, e, d, f, c], pos=ranks,
                    perm=[ab.perm, be.perm], scale=[ab.scale, be.scale],
                    offset=[ab.offset, be.offset], residual=[rb, re])

    if phase == "direct":
        # Paired alternatives differ only in a single direct assignment to A.
        probes = rng.sample([(a, 4, ia, x[ia]), (d, 2, roles[2], unrelated[roles[2]]),
                             (f, 3, roles[3], fallback[roles[3]])], 3)
        pair = []
        for new in rng.sample([v for v in range(-2, 3) if v != x[ia]], 2):
            out = row.fork()
            for local_edit in (False, True):
                if local_edit:
                    out.put(LOCAL, a, REL + ia, VALUE + _coord(new), edit=True)
                for name, sid, role, old in probes:
                    value = new if local_edit and name == a else old
                    out.ask((name, REL + role), sid, _coord(value), roles=evidence[name])
            out.meta.update(crossed_sl=[(0, 0)] * 3 + [(0, 1)] * 3, live_vs_copy=[False] * 6,
                            edge_live=[False, False], branch_pos=[starts[k] for k in (a, b, e, d, f)] + [-1])
            pair.append(out)
        return pair

    revised = x.copy()
    revised[ia] = rng.choice([v for v in range(-2, 3) if v != x[ia]])
    local = rb.copy()
    local[ib] = rng.choice([v for v in (-1, 0, 1) if v != rb[ib]])
    # Most scenes match a complete live chain against complete snapshots.
    # Mixed pairs also test a live downstream edge fed by a frozen upstream one.
    same_mode = rng.random() < .75
    probes = rng.sample(range(4), 4)
    if phase == "one_hop":
        probes.remove(1)
    pair = []
    for live_b in rng.sample([True, False], 2):
        live_e = phase != "one_hop" and (live_b if same_mode else not live_b)
        out = row.fork()
        out.put(LIVE_REF if live_b else COPY_SNAP, b, a)
        if phase != "one_hop":
            out.put(LIVE_REF if live_e else COPY_SNAP, e, b)
        crossed, live = [], []
        # Visit all four worlds chronologically. Undo the local change before
        # C's source-only intervention. No inferred B/E values are restated.
        for s, l in ((0, 0), (0, 1), (1, 0), (1, 1)):
            if l:
                out.put(LOCAL, b, REL + ib, VALUE + _coord(local[ib]), edit=True)
            elif s:
                out.put(LOCAL, b, REL + ib, VALUE + _coord(rb[ib]), edit=True)
                # Remove the proposed link from the ledger without restating
                # F's local default. Its failed calibration already barred use.
                out.put(REVOKED, f, edit=True)
                starts[c] = out.pos
                out.put(BIND_OPEN, c, a, REL + ia, VALUE + _coord(revised[ia]), BIND_CLOSE, edit=True)
            bv = ab.apply(revised if s and live_b else x, local if l else rb)
            ev = be.apply(bv if live_e else b0, re) if phase != "one_hop" else None
            for sid in probes:
                if l and sid >= 2:
                    continue
                name = (b, e, d, f)[sid]
                value = (bv, ev, unrelated, fallback)[sid][roles[sid]]
                out.ask((name, REL + roles[sid]), sid, _coord(value), roles=evidence.get(name, ()))
                crossed.append((s, l))
                live.append((live_b, live_b and live_e, False, False)[sid])
        out.meta.update(crossed_sl=crossed, live_vs_copy=live, edge_live=[live_b, live_e],
                        branch_pos=[starts[k] for k in (a, b, e, d, f, c)])
        pair.append(out)
    return pair


def _r4(row: _Row, rng: Random, cfg: Config, order: list[int] | None = None) -> list[_Row]:
    # A semantic subtree uses one header cell and three atomic leaves. The
    # executor may add any number of physical directory levels above them.
    cell = _cell(cfg, len(row.tokens))
    available = min(3 * len(row.tokens) // 4, _archive_limit(len(row.tokens), cfg.page))
    groups = available // (4 * cell)
    roots = _names(rng, (groups + 3) // 4)
    chosen = rng.randrange(groups)
    for i in range(groups):
        row.pos = 4 * i * cell
        if i % 4 == 0:
            root = roots[i // 4]
            mids = _names(rng, 4)
            policy = _fact(row, cfg, rng, (ROOT, root), False)
        mid = mids[i % 4]
        context = _fact(row, cfg, rng, (MID, root, mid), False)
        leaves = []
        for j, rel in enumerate(rng.sample(range(REL, VALUE), 3)):
            row.pos = (4 * i + j + 1) * cell
            leaves.append(_fact(row, cfg, rng, (root, mid, rel), True))
        if i == chosen:
            target, sibling = rng.sample(leaves, 2)
            probes = [policy, context, target]
    row.archive_end = ((groups * 4 * cell + cfg.page - 1) // cfg.page) * cfg.page
    row.pos = len(row.tokens) - 24
    row.meta["leaf_count"] = groups * 3
    return _alias_pair(row, rng, probes, 2, sibling, order)


def _r5(row: _Row, rng: Random, cfg: Config, sid: int, *, packed: bool = False) -> list[_Row]:
    """G1 sums base facts mod 64. G2 reports presence in bit 5 and the
    effective value (base plus the live delta) in bits 0..4.
    """
    cell = cfg.page if packed else _cell(cfg, len(row.tokens))
    row.archive_end = _archive_limit(len(row.tokens), cfg.page)
    cells = row.archive_end // cell
    if packed and cells < 6:
        raise ValueError("packed R5 needs room for a target and a near-miss scope")
    key = (rng.randrange(ENTITY, REL), rng.randrange(REL, VALUE))
    kinds = (DETAIL, BASE, EXCEP_OPEN) if packed else (DETAIL, BASE, SHARED, EXCEP_OPEN)
    positions = rng.sample(range(cells), len(kinds))
    layout = dict(zip(positions, kinds))
    roles = ((), (), ())
    if packed:
        row.meta["r5_page_roles"] = positions
        detail, base, override = ((i * cell, (i + 1) * cell) for i in positions)
        roles = ((detail, _MISSING, _MISSING), (_MISSING, base, _MISSING),
                 (_MISSING, base, override))
    x, y = rng.randrange(64), rng.randrange(64)
    delta = 0 if sid == 2 else rng.randrange(1, 32)
    # Distractor scopes have their own independent facts and overrides.
    # Include a near miss with the same entity but a different relation.
    target = (key[0] - ENTITY) * 16 + key[1] - REL
    near = target ^ rng.randrange(1, 16)
    others = [near] + rng.sample([i for i in range(64 * 16) if i not in (target, near)],
                                (cells - len(kinds) - 1) // len(kinds))
    rng.shuffle(others)
    distractor = 0
    for index in range(cells):
        row.pos = index * cell
        if index in layout:
            scope = key
            kind = layout[index]
        else:
            address = others[distractor // len(kinds)]
            scope = (ENTITY + address // 16, REL + address % 16)
            kind = kinds[distractor % len(kinds)]
            distractor += 1
        if kind == DETAIL:
            fact = _fact(row, cfg, rng, scope, True)
            if scope == key:
                original = fact
        elif kind == EXCEP_OPEN:
            value = delta if scope == key else rng.randrange(1, 32)
            if value or packed:
                row.put(EXCEP_OPEN, *scope, VALUE + value if value else REVOKED, EXCEP_CLOSE)
        elif packed:
            left, right = (x, y) if scope == key else (rng.randrange(64), rng.randrange(64))
            row.put(REC_OPEN, *scope, BASE, VALUE + left, SHARED, VALUE + right, REC_CLOSE)
        else:
            value = (x if kind == BASE else y) if scope == key else rng.randrange(64)
            row.put(REC_OPEN, *scope, kind, VALUE + value, REC_CLOSE)
    row.pos = row.archive_end

    def request(out: _Row, total: int, override: int) -> None:
        out.put(QUERY_OPEN, *key, QUERY_CLOSE)
        invariant = total % 64
        status = 32 * bool(override) + (invariant + override) % 32
        out.queries.extend((_Query(out.pos, sid, original.value, original.span, goal=0, roles=roles[0]),
                            _Query(out.pos, sid, (invariant,), goal=1, roles=roles[1]),
                            _Query(out.pos, sid, (status,), goal=2, roles=roles[2])))

    request(row, x + y, delta)
    new_total, new_delta = x + y, delta
    if sid == 1:
        role, old = rng.choice(((BASE, x), (SHARED, y)))
        change = rng.randrange(1, 32)
        new_total += change
        edit = (BIND_OPEN, *key, role, VALUE + (old + change) % 64, BIND_CLOSE)
    else:
        new_delta = 0 if sid == 3 else rng.choice([v for v in range(1, 32) if v != delta])
        edit = (EXCEP_OPEN, *key, VALUE + new_delta if new_delta else REVOKED, EXCEP_CLOSE)
    pair = []
    for active in (False, True):
        out = row.fork()
        out.pos = len(row.tokens) - len(edit) - 5
        out.put(MOD_A if active else MOD_B, *edit, edit=active)
        request(out, new_total if active else x + y, new_delta if active else delta)
        pair.append(out)
    return pair


def _pack(regime: str, rows: list[_Row], cfg: Config, device: torch.device | str,
          phase: str | None = None) -> BenchmarkBatch:
    n, length, q = len(rows), len(rows[0].tokens), len(rows[0].queries)

    def tensor(data: Any, dtype: torch.dtype | None = None) -> Tensor:
        return torch.tensor(data, dtype=dtype, device=device)

    def column(field: str) -> Tensor:
        return tensor([[getattr(query, field) for query in row.queries] for row in rows])

    # At each cut R5's three goals share two terminal purchases. Each leaf
    # or summary stop reserves one page. Directory and lateral hops are free.
    purchases = 2 if regime == "r5" else q * cfg.beam * (cfg.max_hops + 1)
    public = PublicBatch(
        tokens=tensor([row.tokens for row in rows]),
        cut=column("cut"),
        valid=torch.ones((n, q), dtype=torch.bool, device=device),
        goal_id=column("goal"),
        preference=tensor([[row.preference] * q for row in rows], torch.float32),
        group_id=torch.zeros((n, q), dtype=torch.long, device=device),
        budget=tensor([[[purchases, purchases * cfg.page]]] * n, torch.float32),
        archive_end=tensor([row.archive_end for row in rows]),
    )
    answers = tensor([[query.answer + (-100,) * (cfg.n_slots - len(query.answer))
                       for query in row.queries] for row in rows])
    is_public = column("is_public")
    spans = column("accept_spans")
    events = torch.zeros((n, length), device=device, dtype=torch.float32)
    indices = [(i, pos) for i, row in enumerate(rows) for pos in row.events]
    if indices:
        batch, positions = zip(*indices)
        events[tensor(batch), tensor(positions)] = 1.
    meta = {key: tensor([row.meta[key] for row in rows]) for key in rows[0].meta}
    meta["slice_names"] = _SLICES[regime]
    if rows[0].queries[0].roles:
        meta["role_spans"] = column("roles")
        meta["role_required"] = meta["role_spans"][..., 0] >= 0
    if regime == "r3":
        if phase == "direct":
            meta["slice_names"] += ("A",)
        meta["ood_combos"] = tuple(
            (tuple(perm), tuple(scale), rank)
            for row in rows[::2]
            for perm, scale, rank in zip(row.meta["perm"], row.meta["scale"], row.meta["pos"])
        )
    targets = Targets(
        regime=regime, answers=answers, slot_mask=answers != -100,
        is_public=is_public, gold_pages=(spans[..., 0, 0] // cfg.page).masked_fill(is_public, -1),
        accept_spans=spans, event_labels=events, slice_id=column("slice_id"), meta=meta,
    )
    return BenchmarkBatch(public, targets)


def sample_batch(regime: str, *, batch_pairs: int, seq_len: int, cfg: Config, seed: int,
                 split: str = "train", device: torch.device | str = "cpu",
                 align_to: PublicBatch | None = None, variant: str = "native",
                 curriculum_phase: str | None = None) -> BenchmarkBatch:
    """Sample adjacent matched worlds. Metadata is row-aligned unless noted.

    fork_pos is the first different token. R3 crossed_sl indexes (source,
    local) per query, live_vs_copy marks a live path from A, and ood_combos
    lists (permutation, signed scales, position rank) once per scene/edge.
    Scalar queries occupy slot zero. Byte tasks always use all 256 classes,
    including when using a small input vocabulary.
    For interchange, align_to matches an independent draw to the public
    request schedule and preferences of a batch of the same regime.

    R1 early_stop uses aligned regions with repeated public records, single
    exceptions and private details, all addressed by the same prompt grammar.
    Compact R3 (direct, one_hop or default crossed) and packed R5 expose
    required evidence roles in Targets only. Compact dev and test/ood split
    the held-out tuples. Native test/ood retain their original full bucket.
    """
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}")
    if variant != "native" and (regime, variant) not in (
        ("r1", "early_stop"), ("r3", "compact"), ("r5", "packed")
    ):
        raise ValueError(f"unsupported variant {variant!r} for {regime}")
    if curriculum_phase is not None and (
        variant != "compact" or curriculum_phase not in ("direct", "one_hop", "crossed")
    ):
        raise ValueError("curriculum_phase must be direct, one_hop or crossed for compact R3")
    if variant in ("compact", "packed") and cfg.page < 16:
        raise ValueError("compact and packed records require at least 16 tokens per page")
    if batch_pairs < 1 or seq_len < 256 or cfg.vocab_size < 256:
        raise ValueError("need positive batch_pairs, seq_len >= 256 and vocab_size >= 256")
    if regime != "r3" and cfg.n_slots < 4:
        raise ValueError("byte copies require at least four answer slots")
    if regime == "r5" and cfg.n_goals < 3:
        raise ValueError("R5 requires three goals")
    if align_to is not None and (align_to.tokens is None or align_to.tokens.shape != (2 * batch_pairs, seq_len)):
        raise ValueError("interchange requires a matching native host batch")

    ood = split in ("dev", "test", "ood")
    dev = None
    if split == "dev" or (ood and variant == "compact"):
        dev = split == "dev"
    scenes = Random(f"{regime}/{split}/{seed}")
    preferences = _PREFERENCES + (_HELD_OUT if ood else ())
    rows = []
    for index in range(batch_pairs):
        if index % 4 == 0:
            slices = scenes.sample(range(4), 4)
        if index % len(preferences) == 0:
            weights = scenes.sample(preferences, len(preferences))
        scene_id = scenes.getrandbits(63)
        if split == "dev":
            scene_id -= 1 << 63
        # Store signed int64 IDs, seed with their unsigned representation.
        # Random itself treats opposite signs identically.
        rng = Random(scene_id % (1 << 64))
        pattern = rng.choices(range(CALM, ENTITY), k=4)
        row = _Row((pattern * ((seq_len + 3) // 4))[:seq_len])
        if regime == "r1":
            pair = _r1_early_stop(row, rng, cfg) if variant == "early_stop" else _r1(row, rng, cfg)
        elif regime == "r2":
            first_cut = int(align_to.cut[2 * index, 0]) if align_to is not None else None
            pair = _r2(row, rng, cfg, first_cut)
        elif regime == "r3":
            pair = _r3(row, rng, cfg, ood, compact=variant == "compact", dev=dev,
                       phase=curriculum_phase)
        elif regime == "r4":
            order = None
            if align_to is not None:
                # At cut - 4 the short ROOT prompt starts, and longer prompts
                # have either MID or a leaf's entity ID. Keep the new keys.
                markers = align_to.tokens[2 * index, align_to.cut[2 * index] - 4]
                order = [{QUERY_OPEN: 0, MID: 1}.get(token, 2) for token in markers.tolist()]
            pair = _r4(row, rng, cfg, order)
        else:
            row.preference = weights[index % len(weights)]
            if align_to is not None:
                row.preference = tuple(align_to.preference[2 * index, 0].tolist())
            pair = _r5(row, rng, cfg, slices[index % 4], packed=variant == "packed")
        fork = next(i for i, (a, b) in enumerate(zip(pair[0].tokens, pair[1].tokens)) if a != b)
        for out in pair:
            out.meta.update(scene_ids=scene_id, fork_pos=fork)
        rows.extend(pair)
    return _pack(regime, rows, cfg, device, curriculum_phase)
