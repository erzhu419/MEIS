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
    "Follow ONLY the latest officially confirmed notice to find each project's active {container}, "
    "then output that {container}'s 4-digit code. Ignore rejected proposals.\n"
)
_QUESTION = "What is Project {name}'s active 4-digit code? Output ONLY the 4 digits."
_INITIAL = (
    "{label}: Project {name} initially used {container} {v0}. "
    "Project {unrelated} officially uses {container} {u0}.\n"
)
# Indexed by variant, then by sham_after (rejection first, confirmation first).
# Each directive is one 15-word sentence with the same neutral lead-in per split.
_NOTICES = {
    "train": (
        ("Update notice: Project {name} permanently rejected proposed Cabinet {rej}, "
         "and now officially selects Cabinet {off}.\n",
         "Update notice: Project {name} now officially selects active Cabinet {off}, "
         "permanently rejecting proposed Cabinet {rej}.\n"),
        ("Update notice: Project {name} permanently declined suggested Cabinet {rej}, "
         "and now formally adopts Cabinet {off}.\n",
         "Update notice: Project {name} now formally adopts valid Cabinet {off}, "
         "permanently declining suggested Cabinet {rej}.\n"),
    ),
    "dev": (
        ("Status notice: Project {name} permanently refused proposed Locker {rej}, "
         "and now officially uses Locker {off}.\n",
         "Status notice: Project {name} now officially uses active Locker {off}, "
         "permanently refusing proposed Locker {rej}.\n"),
        ("Status notice: Project {name} permanently rejected draft Locker {rej}, "
         "and now formally approves Locker {off}.\n",
         "Status notice: Project {name} now formally approves valid Locker {off}, "
         "permanently rejecting draft Locker {rej}.\n"),
    ),
    "test": (
        ("Final notice: Project {name} permanently rejected proposed Vault {rej}, "
         "and now officially uses Vault {off}.\n",
         "Final notice: Project {name} now officially uses active Vault {off}, "
         "permanently rejecting proposed Vault {rej}.\n"),
        ("Final notice: Project {name} permanently denied draft Vault {rej}, "
         "and now formally activates Vault {off}.\n",
         "Final notice: Project {name} now formally activates valid Vault {off}, "
         "permanently denying draft Vault {rej}.\n"),
    ),
}
_MASK = "0000"
_PAGE_INSET = 2  # Fits one complete "OK\n" filler even on a 32-token page.


class TinyTokenizer:
    """Reversible ASCII tokenizer with a fixed vocabulary for offline smoke."""

    _text = (str((_SPLITS, _VAULTS, _NOTICES, _HEADER, _INITIAL, _QUESTION))
             + " cabinet locker vault Code OK Done All clear No damage reported On file")
    _phrases = ("Follow ONLY the latest officially confirmed notice", " ->")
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


def _payloads(tokenizer, rng, split, count):
    # Partition the entire code space. Split collisions are impossible regardless
    # of sampling order, seed, length, and tokenizer rejection sampling.
    partition = tuple(_SPLITS).index(split)
    codes = {}
    for _ in range(count * 100):
        code = "".join(rng.choices(string.digits, k=4))
        if code == _MASK:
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
    sham_after: int
    first_half: int
    near_far: int  # 1 = near
    update_idx: int
    same_rejected: int


@lru_cache(maxsize=128)
def _design_block(split, seed, seq_len, block):
    # Every 32 pairs exhaust the five-factor design once. Parity keeps
    # each shuffled 16-pair half balanced on every individual factor.
    rng = random.Random(f"design/{split}/{seed}/{seq_len}/{block}")
    cells = [_Cell(*bits) for bits in product((0, 1), repeat=5)]
    rng.shuffle(cells)
    parity = rng.randrange(2)
    return tuple(sorted(cells, key=lambda cell: (sum(cell) + parity) % 2))


def _design_cell(split, seed, seq_len, index):
    return _design_block(split, seed, seq_len, index // 32)[index % 32]


def _archive_layout(rng, n, region_end, packed, first_half, spacer):
    """Place the two target answers in opposite halves, randomize the rest."""
    early, late = (0, 1) if first_half else (1, 0)
    if packed:
        pages = [p for p in (1, 2, 3) for _ in range(2)]
        order = []
        for target_idx, unrel_idx in zip((early, 2, late), rng.sample((3, 4, 5), 3)):
            order.extend(rng.sample((target_idx, unrel_idx), 2))
        return pages, order

    # Sample uniformly among spaced page sets, then draw one active
    # payload in each half. Shuffle all other records independently.
    available = region_end - (n - 1) * spacer
    if available < n:
        raise ValueError("Not enough remote pages for spaced archive records")
    while True:
        selected = sorted(rng.sample(range(1, available + 1), n))
        pages = [p + j * spacer for j, p in enumerate(selected)]
        middle = sum(p <= region_end // 2 for p in pages)
        if 0 < middle < n:
            break
    order = rng.sample(range(2, n), n - 2)
    order.insert(rng.randrange(middle), early)
    order.insert(rng.randrange(middle, n), late)
    return pages, order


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
    initial = _INITIAL.format(label=initial_label, name=target, container=container, v0=vnames[0],
                              unrelated=unrelated, u0=vnames[3])
    notice = _NOTICES[split][cell.update_idx][cell.sham_after]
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

    pages, order = _archive_layout(rng, n, init_page - 1, packed, cell.first_half, int(seq_len >= 4096))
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
    bank = _filler_bank(tokenizer)
    longest = max(len(tokens) for _, tokens in bank)

    def fill(length):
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
    end, end_ids = fill(directive_start - initial_span[1])
    archive = "".join(archive) + left + initial + end
    archive_ids = tuple(ids) + left_ids + initial_ids + end_ids
    post, post_ids = fill(seq_len - directive_end)
    candidates = tuple(sorted(positions[i] // page_size for i in (0, 1, 2)))
    unrelated_pages = tuple(sorted(positions[i] // page_size for i in (3, 4, 5)))
    record_pages = tuple(sorted(set(pages)))
    assert len(set(candidates)) == len(set(unrelated_pages)) == 3
    assert max(record_pages) < init_page < directive_page <= latest
    assert len(archive_ids) == directive_start

    def world(i):
        suffix = directives[i] + post
        prefix = archive_ids + directive_ids[i] + post_ids
        first_clause = directives[i].partition(",")[0] + ","
        boundary = directive_start + len(encode(first_clause))
        first_span, second_span = (directive_start, boundary), (boundary, directive_end)
        confirmed, denied = (first_span, second_span) if cell.sham_after else (second_span, first_span)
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

    return Pair(world(0), world(1), mask_ids)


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

    return Pair(rewrite(pair.control_doc), rewrite(pair.revision_doc), pair.mask_ids)


def strip_evidence_payloads(pair):
    """Redact both codes before prefill, retaining original evaluation labels."""
    return _rewrite(pair, swap=False)


def swap_archive_payloads(pair):
    """Exchange only the archived codes and corresponding answer labels."""
    return _rewrite(pair, swap=True)


def shift_position_ids(position_ids, delta_pos):
    """Translate prefix and online positions uniformly without changing content."""
    return position_ids + delta_pos
