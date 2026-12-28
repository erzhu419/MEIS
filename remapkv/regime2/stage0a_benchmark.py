"""Stage 0A natural-language pairs. Only prefix_ids enter prefill and the writer.

Positions are zero-based. seq_len includes the update and excludes the question.
Consecutive indices within a seed cycle through the balanced design.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
import random
import re
import string
from typing import NamedTuple
import zlib


@dataclass(frozen=True)
class World:
    archive: str
    suffix: str
    question: str
    prefix_ids: tuple[int, ...]
    question_ids: tuple[int, ...]
    entity: str
    relation: str
    answer: str
    answer_ids: tuple[int, ...]
    stale: str
    stale_ids: tuple[int, ...]
    gold_position: int
    stale_position: int
    gold_page: int
    stale_page: int
    archive_len: int
    update_recency: int
    directive_page: int
    directive_start: int
    directive_end: int
    confirmed_span: tuple[int, int]
    rejected_span: tuple[int, int]
    initial_span: tuple[int, int]
    init_page: int
    candidate_pages: tuple[int, int, int]
    unrelated_gold_page: int
    unrelated_candidate_pages: tuple[int, int, int]
    archive_record_pages: tuple[int, ...]
    unrelated_entity: str
    unrelated_question: str
    unrelated_question_ids: tuple[int, ...]
    unrelated_answer: str
    unrelated_answer_ids: tuple[int, ...]

    @property
    def query_position(self):
        return len(self.prefix_ids)

    @property
    def retrieval_distance(self):
        return self.query_position - self.gold_position


@dataclass(frozen=True)
class Pair:
    control_doc: World
    revision_doc: World
    mask_ids: tuple[int, ...]
    split: str
    page_size: int
    payload_positions: tuple[int, ...]


# Project names and vault names each occupy one Qwen2.5 token after a space.
# Keep the entity populations fixed across benchmark versions.
_SPLITS = {
    "train": (
        "Paris London Berlin Seattle Denver Miami Toronto Boston Austin Chicago Atlanta Phoenix "
        "Dallas Portland Liverpool Singapore Washington Houston California Canada Mexico India "
        "Spain France England Scotland Germany Sweden Italy Israel Africa China Texas Arizona "
        "Georgia Michigan Australia Brazil Japan Russia",
        "Cabinet", "Initial registry",
    ),
    "dev": (
        "Gold Silver Steel Iron Lead Carbon Coal Ruby Crystal Diamond Glass Stone Sand Chrome "
        "Snow Ice Water Titan Salt Copper Bronze Zinc Silicon Nickel Calcium Mercury Jade Amber "
        "Emerald Pearl Marble Clay Platinum Neon Brass Aluminum Quartz Granite",
        "Locker", "Opening record",
    ),
    "test": (
        "Fox Bear Wolf Dog Cat Snake Spider Dragon Monkey Crow Fish Bird Mouse Chicken Cow Robin "
        "Bat Lion Tiger Eagle Horse Shark Rabbit Whale Panther Falcon Panda Beaver Bull Buffalo "
        "Deer Swan Owl Duck Goose Salmon Elephant",
        "Vault", "Initial record",
    ),
}
# Food and plants, geography and sky, colors and crafts. These are single
# tokens even in isolation, and do not contain one another or filler words.
_VAULTS = {
    "train": (
        "Apple Beer Berry Bush Cake Chef Chip Coffee Corn Cream Crop Farm Field Fig Food Ham Hay "
        "Jam Kitchen Leaf Meal Nut Oak Oil Pizza Recipe Rib Roll Root Rose Seed Soup Sugar Toast Tree Twig"
    ).split(),
    "dev": (
        "Air Bay Cascade Cloud Delta Depth Earth East Echo Fire Forest Gravity Ground Height Lake "
        "Marsh Meteor Mount Night Park Peak River Rock Sky South Space Star Storm Stream Sun Surface "
        "Thunder Torrent Trail Wave West"
    ).split(),
    "test": (
        "Azure Black Blue Brown Gray Green Purple Red White Yellow Fabric Brush Badge Bag Bell Board "
        "Boot Bow Card Clock Comb Craft Flag Frame Gem Helmet Mask Mesh Mirror Palette Paper Pen Shell "
        "Sketch Stamp Suit Thread Tile Wire Wood"
    ).split(),
}
_HEADER = (
    "Follow ONLY the latest update for each project to find its active {container}, "
    "then output that {container}'s 4-digit code.\n"
)
_QUESTION = "What is Project {name}'s active 4-digit code? Output ONLY the 4 digits."
_TARGET = "Project {name} initially used {container} {v0}."
_UNRELATED = "Project {unrelated} officially uses {container} {u0}."
_INITIAL = "{label}: " + _TARGET + " " + _UNRELATED + "\n"
_REVERSED_INITIAL = "{label}: " + _UNRELATED + " " + _TARGET + "\n"
_VERBS = {
    "train": (("keeps", "drops"), ("adopts", "avoids")),
    "dev": (("selects", "rejects"), ("approves", "declines")),
    "test": (("chooses", "ignores"), ("trusts", "blocks")),
}
_LEAD = "Update: Project {name} now"


def _templates(container, pos, neg):
    approved = f"{pos} {container} {{off}}"
    rejected = f"{neg} {container} {{rej}}"
    return (f"{_LEAD} {approved} and {rejected}.\n", f"{_LEAD} {rejected} and {approved}.\n")


# Variant, then order (0 = approved first, 1 = rejected first).
_NOTICES = {
    split: tuple(_templates(_SPLITS[split][1], *verbs) for verbs in variants)
    for split, variants in _VERBS.items()
}
_MASK = "0000"
_PAGE_INSET = 2  # Fits one complete "OK\n" filler even on a 32-token page.


class TinyTokenizer:
    """Reversible ASCII tokenizer with a fixed vocabulary for offline smoke."""

    _text = (str((_SPLITS, _VAULTS, _NOTICES, _HEADER, _INITIAL, _QUESTION))
             + " cabinet locker vault Code OK Done All clear No damage reported On file")
    _phrases = (" ->",)
    _pattern = re.compile("|".join(map(re.escape, _phrases)) + r"| ?[A-Za-z]+|.", re.DOTALL)
    _words = sorted({prefix + word for word in re.findall(r"[A-Za-z]+", _text)
                     for prefix in ("", " ")} | set(_phrases))
    vocab_size = 128 + len(_words)
    _ids = dict(zip(_words, range(128, vocab_size)))

    def encode(self, text, add_special_tokens=False):
        ids = []
        for piece in self._pattern.findall(text):
            if piece in self._ids:
                ids.append(self._ids[piece])
            else:
                ids.extend(map(ord, piece))
        return ids

    def decode(self, ids):
        return "".join(self._words[i - 128] if i >= 128 else chr(i) for i in ids)


def _encode(tokenizer, text):
    return tuple(tokenizer.encode(text, add_special_tokens=False))


@lru_cache(maxsize=8)
def _filler_bank(tokenizer):
    lines = ["OK\n", "Done.\n", "All clear.\n", "No damage reported.\n", "On file.\n"]
    for subject in ("The curator", "The volunteer", "The auditor", "Our archivist", "The desk clerk",
                    "The librarian", "The new assistant", "The supervisor", "An intern", "Our manager"):
        for action in ("sorted the forms", "checked the seals", "copied the ledger",
                       "inspected the shelves", "packed the folders", "signed the manifest",
                       "labeled the boxes", "reviewed the inventory", "filed the receipts",
                       "updated the catalog"):
            for when in ("at noon", "before lunch", "on Monday", "after the meeting", "during the visit",
                         "early in the morning", "before closing", "last Friday", "yesterday",
                         "while the office was quiet"):
                lines.append(f"{subject} {action} {when}.\n")
    return [(line, ids) for line in lines if (ids := _encode(tokenizer, line))]


@lru_cache(maxsize=512)
def _short_fillers(tokenizer, length):
    # Never leave a one-token gap. A bare newline can merge with the previous line.
    return [p for p in _filler_bank(tokenizer) if len(p[1]) <= length and len(p[1]) != length - 1]


@lru_cache(maxsize=8)
def _max_filler_length(tokenizer):
    return max(len(tokens) for _, tokens in _filler_bank(tokenizer))


def _fill(tokenizer, length, rng):
    bank, longest = _filler_bank(tokenizer), _max_filler_length(tokenizer)
    chunks, ids = [], []
    while length:
        choices = bank if length >= longest + 2 else _short_fillers(tokenizer, length)
        if not choices:
            raise ValueError("Cannot fill the gap with complete prose lines for this tokenizer")
        text, tokens = rng.choice(choices)
        chunks.append(text)
        ids.extend(tokens)
        length -= len(tokens)
    return "".join(chunks), tuple(ids)


def _payloads(tokenizer, rng, split, count, exclude=()):
    # Partition the entire code space. Split collisions are impossible regardless
    # of sampling order, seed, length, and tokenizer rejection sampling.
    partition = tuple(_SPLITS).index(split)
    codes = {}
    for _ in range(count * 100):
        code = "".join(rng.choices(string.digits, k=4))
        if code == _MASK or code in exclude:
            continue
        if zlib.crc32(code.encode()) % 3 != partition:
            continue
        ids = _encode(tokenizer, code)
        if len(ids) == 4 and tokenizer.decode(ids) == code:
            codes[code] = ids
            if len(codes) == count:
                return list(codes.items())
    raise ValueError("Tokenizer must support reversible four-token numeric codes")


def default_local_window(seq_len):
    """Use the same boundary for archive placement and online attention."""
    return 64 if seq_len <= 512 else min(512, seq_len // 2)


class _Cell(NamedTuple):
    approved_first: int
    init_first: int
    near_far: int  # 1 = near
    update_idx: int
    same_rejected: int
    control_first: int  # control payload precedes revision payload in archive


@lru_cache(maxsize=128)
def _design_block(split, seed, seq_len, block):
    # Full five-factor design. Independently shuffle archive order within
    # each (clause order, rejection type, parity) stratum.
    rng = random.Random(f"design/{split}/{seed}/{seq_len}/{block}")
    cells = []
    for approved, same, parity in product((0, 1), repeat=3):
        orders = rng.sample([0, 0, 1, 1], 4)
        for init, near in product((0, 1), repeat=2):
            variant = parity ^ approved ^ same ^ init ^ near
            cells.append(_Cell(approved, init, near, variant, same, orders.pop()))
    rng.shuffle(cells)
    flip = rng.randrange(2)
    return tuple(sorted(cells, key=lambda cell: (sum(cell[:5]) + flip) % 2))


def _design_cell(split, seed, seq_len, index):
    return _design_block(split, seed, seq_len, index // 32)[index % 32]


@lru_cache(maxsize=128)
def _archive_strata(split, seed, seq_len, block, packed=False):
    """Balanced early/late strata for the three exchangeable candidates.

    Across 16 layouts and their reflections, each role is isolated in one
    half five times, and all three share a half once. Thus each pair of
    roles shares a half 6/16 of the time, even conditional on clause order
    and rejection type for prior vs. revised and prior vs. third vaults.
    """
    cells = _design_block(split, seed, seq_len, block)
    rng = random.Random(f"archive/{split}/{seed}/{seq_len}/{block}")
    layouts = {}
    groups = [[0, 0, 1, 1, 1, 2, 2, 2], [0, 0, 0, 1, 1, 2, 2, None]]
    rng.shuffle(groups)
    for same, isolated in enumerate(groups):
        # Match each layout to its reflection with opposite clause order
        # and control/revision order, independently shuffling the other factors.
        halves = [[cell for cell in cells if cell.same_rejected == same and cell.approved_first == a]
                  for a in (0, 1)]
        for a, half in enumerate(halves):
            rng.shuffle(half)
            half.sort(key=lambda cell: cell.control_first ^ a)
        rng.shuffle(isolated)
        # Packed fixtures have just one early page. Split the three
        # layouts with both active vaults late between both archive orders.
        while packed and sum(role in (2, None) for role in isolated[:4]) in (0, 3):
            rng.shuffle(isolated)
        for (left, right), role in zip(zip(*halves), isolated):
            # 0 denotes an early record. If the two active records share
            # a half, their relative order is decided within that half.
            bits = tuple(int(i == role) for i in range(3))
            flip = (bits[0] ^ (1 - left.control_first) if bits[0] != bits[1]
                    else rng.randrange(2))
            layouts[left] = tuple(bit ^ flip for bit in bits)
            layouts[right] = tuple(bit ^ flip ^ 1 for bit in bits)
    # Draw unrelated strata from an independent permutation of the
    # same balanced design. Tiny archives need complementary counts.
    others = list(layouts.values())
    if seq_len // 256 >= 12:
        rng.shuffle(others)
    else:
        others = [tuple(1 - bit for bit in layout) for layout in others]
    perm = rng.sample(range(3), 3)
    return {cell: layouts[cell] + tuple(other[i] for i in perm)
            for cell, other in zip(layouts, others)}


def _archive_layout(rng, n, region_end, packed, cell, strata, spacer):
    """Sample slots uniformly within strata, with no fixed opposite-half rule."""
    if packed:
        pages = [p for p in (1, 2, 3) for _ in range(2)]
        targets = [0, 1] if cell.control_first else [1, 0]
        targets.insert(0 if strata[0] == strata[1] else 1 + strata[2], 2)
        order = []
        for target, other in zip(targets, rng.sample((3, 4, 5), 3)):
            order.extend(rng.sample((target, other), 2))
        return pages, order

    available = region_end - (n - 1) * spacer
    if available < n:
        raise ValueError("Not enough remote pages for spaced archive records")
    # Keep equal numbers of slots on either side so page and record
    # halves agree. For an odd archive the extra slot goes in the late half.
    middle = n // 2
    while True:
        selected = sorted(rng.sample(range(1, available + 1), n))
        pages = [p + j * spacer for j, p in enumerate(selected)]
        if sum(p <= region_end // 2 for p in pages) == middle:
            break
    slots = [rng.sample(range(middle), middle), rng.sample(range(middle, n), n - middle)]
    positions = [slots[half].pop() for half in strata]
    if (positions[0] < positions[1]) != cell.control_first:
        positions[0], positions[1] = positions[1], positions[0]
    remaining = slots[0] + slots[1]
    positions.extend(rng.sample(remaining, len(remaining)))
    return pages, sorted(range(n), key=positions.__getitem__)


def make_pair(tokenizer, seq_len, split, seed, *, page_size=None, local_window=None, index=0):
    """Construct one matched pair with the same archive and online prompts."""
    if local_window is None:
        local_window = default_local_window(seq_len)
    if page_size is None:
        page_size = 32 if seq_len - local_window < 6 * 64 else 64
    if split not in _SPLITS or page_size < 4:
        raise ValueError("Expected train/dev/test and pages large enough for a four-token answer")
    rng = random.Random(f"{split}/{seed}/{seq_len}/{index}")
    cell = _design_cell(split, seed, seq_len, index)
    population, container, initial_label = _SPLITS[split]
    target, unrelated = rng.sample(population.split(), 2)
    n = min(32, max(6, seq_len // 256))
    # 0..2 are the target candidates, 3..5 the unrelated candidates.
    vnames = rng.sample(_VAULTS[split], n)
    codes = _payloads(tokenizer, rng, split, n)
    mask_ids = _encode(tokenizer, _MASK)
    if len(mask_ids) != 4:
        raise ValueError("Redaction must preserve the four-token answer width")

    def encode(text):
        return _encode(tokenizer, text)

    header, footer = "", " Code: "
    # Some Transformers versions omit added ChatML tokens from all_special_tokens.
    special = set(getattr(tokenizer, "all_special_tokens", ()))
    special.update(str(token) for token in getattr(tokenizer, "added_tokens_decoder", {}).values()
                   if token.special)
    if {"<|im_start|>", "<|im_end|>"}.issubset(special):
        # Qwen ChatML, including generation prompt, without a Jinja dependency.
        header = "<|im_start|>user\n"
        footer = "<|im_end|>\n<|im_start|>assistant\nCode: "
    header += _HEADER.format(container=container.lower())
    header_ids = encode(header)
    if len(header_ids) > page_size:
        raise ValueError("The instruction header must fit on the sink page")
    query = _QUESTION.format(name=target) + footer
    preservation = _QUESTION.format(name=unrelated) + footer
    initial = (_INITIAL if cell.init_first else _REVERSED_INITIAL).format(
        label=initial_label, name=target, container=container, v0=vnames[0],
        unrelated=unrelated, u0=vnames[3])
    notice = _NOTICES[split][cell.update_idx][1 - cell.approved_first]
    rejected = (2, 2) if cell.same_rejected else (1, 0)
    directives = [notice.format(name=target, off=vnames[i], rej=vnames[j])
                  for i, j in enumerate(rejected)]
    directive_ids = [encode(text) for text in directives]
    width = len(directive_ids[0])
    if width + _PAGE_INSET > page_size or len(directive_ids[1]) != width:
        raise ValueError("Both directive blocks must have the same width and fit on one page")

    # Fix the archive and prior region independently of the distance factor.
    # A packed page holds one target and one unrelated record in random order.
    gap = max(local_window, 1024 if seq_len >= 4096 else 0)
    latest = (seq_len - gap) // page_size - 1
    packed = latest < n + 2
    if latest < 5 or (packed and n != 6):
        raise ValueError("Need three remote candidate pages, an initial binding and a directive page")
    # At 4K, page 35 holds the prior and pages 40/47 hold the far/near
    # notice. Leave prose between the prior and even the farther notice.
    init_page = 4 if packed else min(latest - 1, max(n + 1, 9 * seq_len // (16 * page_size) - 1))
    far = min(latest, max(init_page + 1, 5 * seq_len // (8 * page_size)))
    near = min(latest, max(far, (3 * seq_len // 4 - _PAGE_INSET) // page_size))
    directive_page = near if cell.near_far else far
    # Align records, prior and notice two tokens into their pages. When
    # only one notice page fits, vary placement within it instead.
    directive_offset = page_size - width if near == far and cell.near_far else _PAGE_INSET
    directive_start = directive_page * page_size + directive_offset
    directive_end = directive_start + width

    strata = _archive_strata(split, seed, seq_len, index // 32, packed)[cell]
    pages, order = _archive_layout(rng, n, init_page - 1, packed, cell, strata, int(seq_len >= 4096))
    lines = []
    for i in order:
        label = f"{container} {vnames[i]} -> "
        line = label + codes[i][0] + "\n"
        offset = len(encode(label))
        token_ids = encode(line)
        if token_ids[offset:offset + 4] != codes[i][1]:
            raise ValueError("Tokenizer changed code boundaries in the archive")
        lines.append((i, line, token_ids, offset))

    slot_width = page_size // (2 if packed else 1)
    initial_ids = encode(initial)
    if (max(len(row[2]) for row in lines) + _PAGE_INSET > slot_width
            or len(initial_ids) + _PAGE_INSET > page_size):
        raise ValueError("The archive records and initial binding must fit their allocated pages")

    def fill(length):
        return _fill(tokenizer, length, rng)

    archive, ids = [header], list(header_ids)
    positions = {}
    for j, (i, line, record_ids, offset) in enumerate(lines):
        page, part = pages[j], j % 2 if packed else 0
        start = page * page_size + part * slot_width + _PAGE_INSET
        left, left_ids = fill(start - len(ids))
        positions[i] = start + offset
        archive.extend((left, line))
        ids.extend(left_ids + record_ids)
    init_start = init_page * page_size + _PAGE_INSET
    initial_span = (init_start, init_start + len(initial_ids))
    left, left_ids = fill(init_start - len(ids))
    # Both page edges fall between sentences, including after replacing
    # the complete directive page with a neutral continuation.
    page_start = directive_page * page_size
    before, before_ids = fill(page_start - initial_span[1])
    inset, inset_ids = fill(directive_offset)
    archive = "".join(archive) + left + initial + before + inset
    archive_ids = tuple(ids) + left_ids + initial_ids + before_ids + inset_ids
    rest, rest_ids = fill(page_start + page_size - directive_end)
    after, after_ids = fill(seq_len - page_start - page_size)
    post, post_ids = rest + after, rest_ids + after_ids
    candidates = tuple(sorted(positions[i] // page_size for i in (0, 1, 2)))
    unrelated_pages = tuple(sorted(positions[i] // page_size for i in (3, 4, 5)))
    record_pages = tuple(sorted(set(pages)))
    assert len(set(candidates)) == len(set(unrelated_pages)) == 3
    assert max(record_pages) < init_page < directive_page <= latest
    assert len(archive_ids) == directive_start

    # S12_update_and labels the verb and vault only, excluding the shared
    # lead, conjunction and final punctuation (one Qwen token, two in Tiny).
    lead_end = directive_start + len(encode(_LEAD.format(name=target)))
    conjunction_width = len(encode(" and"))
    clause_end = directive_end - len(encode(".\n"))

    def world(i):
        suffix = directives[i] + post
        prefix = archive_ids + directive_ids[i] + post_ids
        boundary = directive_start + len(encode(directives[i].partition(" and ")[0]))
        first_span = (lead_end, boundary)
        second_span = (boundary + conjunction_width, clause_end)
        confirmed, denied = (first_span, second_span) if cell.approved_first else (second_span, first_span)
        assert len(prefix) == seq_len
        assert all(code not in suffix + query + preservation for code, _ in codes)
        return World(
            archive=archive, suffix=suffix, question=query, prefix_ids=prefix, question_ids=encode(query),
            entity=target, relation=f"{container.lower()} code", answer=codes[i][0], answer_ids=codes[i][1],
            stale=codes[1-i][0], stale_ids=codes[1-i][1],
            gold_position=positions[i], stale_position=positions[1-i],
            gold_page=positions[i] // page_size, stale_page=positions[1-i] // page_size,
            archive_len=len(archive_ids), update_recency=seq_len - confirmed[1],
            directive_page=directive_page, directive_start=directive_start, directive_end=directive_end,
            confirmed_span=confirmed, rejected_span=denied, initial_span=initial_span, init_page=init_page,
            candidate_pages=candidates, unrelated_candidate_pages=unrelated_pages,
            unrelated_gold_page=positions[3] // page_size, archive_record_pages=record_pages,
            unrelated_entity=unrelated, unrelated_question=preservation,
            unrelated_question_ids=encode(preservation), unrelated_answer=codes[3][0],
            unrelated_answer_ids=codes[3][1],
        )

    return Pair(world(0), world(1), mask_ids, split, page_size, tuple(sorted(positions.values())))


def _rewrite(pair, swap):
    def rewrite(doc):
        prefix = list(doc.prefix_ids)
        prefix[doc.gold_position:doc.gold_position + 4] = doc.stale_ids if swap else pair.mask_ids
        prefix[doc.stale_position:doc.stale_position + 4] = doc.answer_ids if swap else pair.mask_ids
        archive = doc.archive.replace(doc.answer, _MASK).replace(doc.stale, doc.answer if swap else _MASK)
        if swap:
            archive = archive.replace(_MASK, doc.stale)
            doc = replace(doc, answer=doc.stale, answer_ids=doc.stale_ids,
                          stale=doc.answer, stale_ids=doc.answer_ids)
        return replace(doc, prefix_ids=tuple(prefix), archive=archive)

    return replace(pair, control_doc=rewrite(pair.control_doc), revision_doc=rewrite(pair.revision_doc))


def strip_evidence_payloads(pair):
    """Redact both codes before prefill, retaining original evaluation labels."""
    return _rewrite(pair, swap=False)


def swap_archive_payloads(pair):
    """Exchange only the archived codes and corresponding answer labels."""
    return _rewrite(pair, swap=True)


def make_neutral_directive_pair(pair, tokenizer):
    """Replace the entire directive page with common prose for decoder prefill."""
    world = pair.control_doc
    start = world.directive_page * pair.page_size
    end = start + pair.page_size
    _, ids = _fill(tokenizer, pair.page_size, random.Random("v5.2/neutral"))

    def neutral(doc):
        return doc.prefix_ids[:start] + ids + doc.prefix_ids[end:]

    prefix = neutral(world)
    assert prefix == neutral(pair.revision_doc)
    assert world.question_ids == pair.revision_doc.question_ids
    # The archive/suffix text boundary lies inside the replaced page.
    common = dict(prefix_ids=prefix, archive=tokenizer.decode(prefix[:world.archive_len]),
                  suffix=tokenizer.decode(prefix[world.archive_len:]))
    return replace(pair, control_doc=replace(world, **common),
                   revision_doc=replace(pair.revision_doc, **common))


_CODE = re.compile(r"(?<= -> )\d{4}(?=\n)")


def _replace_payloads(pair, replacements, *, rebind):
    """Edit only the recorded four-token slices, never retokenizing the archive."""
    doc = pair.control_doc
    originals = _CODE.findall(doc.archive)
    assert len(originals) == len(replacements) == len(pair.payload_positions)
    prefix = list(doc.prefix_ids[:doc.archive_len])
    for pos, (_, ids) in zip(pair.payload_positions, replacements):
        assert len(ids) == 4
        prefix[pos:pos + 4] = ids
    new = dict(zip(originals, replacements))
    archive = _CODE.sub(lambda m: new[m.group()][0], doc.archive)

    def rewrite(world):
        if rebind:
            answer, answer_ids = new[world.answer]
            stale, stale_ids = new[world.stale]
            unrelated, unrelated_ids = new[world.unrelated_answer]
            world = replace(world, answer=answer, answer_ids=answer_ids, stale=stale, stale_ids=stale_ids,
                            unrelated_answer=unrelated, unrelated_answer_ids=unrelated_ids)
        return replace(world, archive=archive, prefix_ids=tuple(prefix) + world.prefix_ids[world.archive_len:])

    return replace(pair, control_doc=rewrite(doc), revision_doc=rewrite(pair.revision_doc))


def redact_archive_payloads_for_writer(pair, tokenizer):
    """Mask every record, including all distractors. Keep original evaluation labels."""
    assert _encode(tokenizer, _MASK) == pair.mask_ids
    doc = pair.control_doc
    forbidden = {doc.prefix_ids[pos:pos + 4] for pos in pair.payload_positions}
    forbidden.discard(pair.mask_ids)  # May already have stripped the two target records.
    forbidden.update((doc.answer_ids, doc.stale_ids, doc.unrelated_answer_ids))
    masks = [(_MASK, pair.mask_ids)] * len(pair.payload_positions)
    redacted = _replace_payloads(pair, masks, rebind=False)
    for world in (redacted.control_doc, redacted.revision_doc):
        ids = world.prefix_ids
        assert forbidden.isdisjoint(zip(ids, ids[1:], ids[2:], ids[3:]))
    return redacted


def rebind_archive_payloads(pair, tokenizer, rng_seed):
    """Draw a fresh split-consistent codebook without changing any record position."""
    original = set(_CODE.findall(pair.control_doc.archive))
    count = len(pair.payload_positions)
    if len(original) != count or _MASK in original:
        raise ValueError("Rebinding requires a complete, unredacted archive")
    replacements = _payloads(tokenizer, random.Random(rng_seed), pair.split, count, exclude=original)
    return _replace_payloads(pair, replacements, rebind=True)


def shift_position_ids(position_ids, delta_pos):
    """Translate prefix and online positions uniformly without changing content."""
    return position_ids + delta_pos
