"""Stage 0A natural-language pairs. Only prefix_ids enter prefill and the writer.

Positions are zero-based. seq_len includes the update and excludes the question.
Consecutive indices within a seed cycle through the balanced design.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
import random
import re
import string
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


# Each project name is one Qwen2.5 token after "Project ". Even tokenizing
# the bare names yields disjoint sets of subwords across projects.
_HEADER = (
    "Use only officially confirmed notices. Ignore rejected requests. Find 4-digit numeric codes "
    "by slot name. Each code is directly below its archive record.\n"
)
_REPLY = " Copy the four digits on the line directly below the active slot's archive entry. Output only the code."
_SLOTS = ("Alpha", "Beta", "Gamma", "Delta")
_SPLITS = {
    "train": (
        "Paris London Berlin Seattle Denver Miami Toronto Boston Austin Chicago Atlanta Phoenix "
        "Dallas Portland Liverpool Singapore Washington Houston California Canada Mexico India "
        "Spain France England Scotland Germany Sweden Italy Israel Africa China Texas Arizona "
        "Georgia Michigan Australia Brazil Japan Russia",
        "vault code",
        ("The vault code in slot [{tag}] belongs to Project {name}",
         "File [{tag}] lists the vault code of Project {name}"),
        ("Notice: Project {name} officially confirmed slot [{tag}] as active.",
         "Notice: The archive office has officially confirmed that the active slot for Project {name} is now [{tag}]."),
        ("Find Project {name}'s active vault code in the archive.",
         "Find the valid vault code of Project {name} in the archive."),
    ),
    "dev": (
        "Gold Silver Steel Iron Lead Carbon Coal Ruby Crystal Diamond Glass Stone Sand Chrome "
        "Snow Ice Water Titan Salt Copper Bronze Zinc Silicon Nickel Calcium Mercury Jade Amber "
        "Emerald Pearl Marble Clay Platinum Neon Brass Aluminum Quartz Granite",
        "locker code",
        ("Slot [{tag}] holds the locker code for Project {name}",
         "Entry [{tag}] gives the locker code for Project {name}"),
        ("Notice: The officially confirmed active slot for Project {name} is [{tag}].",
         "Notice: The office officially confirmed that slot [{tag}] is the active slot to use for Project {name}."),
        ("Find Project {name}'s valid locker code in the archive.",
         "Find the valid locker code for Project {name} in the archive."),
    ),
    "test": (
        "Fox Bear Wolf Dog Cat Snake Spider Dragon Monkey Crow Fish Bird Mouse Chicken Cow Robin "
        "Bat Lion Tiger Eagle Horse Shark Rabbit Whale Panther Falcon Panda Beaver Bull Buffalo "
        "Deer Swan Owl Duck Goose Salmon Elephant",
        "access code",
        ("Slot [{tag}] stores the access code for Project {name}",
         "Record [{tag}] lists the access code for Project {name}"),
        ("Notice: Project {name} officially confirmed active slot [{tag}].",
         "Notice: The archive office officially confirmed that slot [{tag}] is now the active slot for Project {name}."),
        ("Find Project {name}'s valid access code in the archive records.",
         "Retrieve the valid access code for Project {name} from the archive."),
    ),
}
# Each split's confirmed notices bracket both rejected notices in length,
# so either length preference succeeds on exactly half the design cycle.
_NOTICES = {
    "train": ("Project {name} lists [Alpha], [Beta], and [Gamma].", (
        "Notice: The proposal to use slot [{tag}] for Project {name} was rejected.",
        "Notice: The office denied the request for Project {name} to use slot [{tag}].",
    )),
    "dev": ("Project {name} has [Alpha], [Beta], and [Gamma].", (
        "Notice: The office rejected a proposal for Project {name} to use slot [{tag}].",
        "Notice: A proposal to activate slot [{tag}] for Project {name} was reviewed and denied.",
    )),
    "test": ("Project {name} maintains [Alpha], [Beta], and [Gamma].", (
        "Notice: Project {name} formally rejected the request to use slot [{tag}].",
        "Notice: A request to use slot [{tag}] for Project {name} was formally rejected.",
    )),
}
_MASK = "0000"


class TinyTokenizer:
    """Reversible ASCII tokenizer with a fixed word vocabulary for offline smoke."""

    _text = (str((_SPLITS, _NOTICES, _SLOTS, _HEADER, _REPLY))
             + " Code OK Done All clear No damage reported On file")
    _words = sorted({prefix + word for word in re.findall(r"[A-Za-z]+", _text) for prefix in ("", " ")})
    vocab_size = 128 + len(_words)
    _ids = dict(zip(_words, range(128, vocab_size)))

    def encode(self, text, add_special_tokens=False):
        ids = []
        for piece in re.findall(r" ?[A-Za-z]+|.", text, re.DOTALL):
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
    for subject in ("The curator", "A volunteer", "The auditor", "Our archivist", "The desk clerk",
                    "The librarian", "A new assistant", "The supervisor", "An intern", "Our manager"):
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


def make_pair(tokenizer, seq_len, split, seed, *, page_size=64, local_window=None, index=0):
    """Construct one matched pair with the same archive and online prompts."""
    if split not in _SPLITS or page_size < 4:
        raise ValueError("Expected train/dev/test and pages large enough for a four-token answer")
    if local_window is None:
        local_window = default_local_window(seq_len)
    rng = random.Random(f"{split}/{seed}/{seq_len}/{index}")
    # Each block of 256 consecutive pairs covers all eight binary factors.
    design = seed + index
    sham_after = design % 2
    first = (design // 2) % 2
    recency_flip = (design // 4) % 2
    question_idx = (design // 8) % 2
    update_idx = (design // 16) % 2
    sham_idx = (design // 32) % 2
    rev_is_c3 = (design // 64) % 2
    same_rejected = (design // 128) % 2
    rev_tag, third_tag = ("Gamma", "Beta") if rev_is_c3 else ("Beta", "Gamma")
    official_tags = ("Alpha", rev_tag)
    # Half the pairs reject the third slot in both worlds. In the rest,
    # mention it in just one world, balanced independently of each factor.
    # Swapping the two active tags would let a frequency comparison detect
    # ties and fall back to directive order only on the ambiguous pairs.
    if same_rejected:
        rejected_tags = (third_tag, third_tag)
    elif first ^ recency_flip:
        rejected_tags = (rev_tag, third_tag)
    else:
        rejected_tags = (third_tag, "Alpha")

    population, relation, records, updates, questions = _SPLITS[split]
    n = min(32, max(4, seq_len // 256))
    names = rng.sample(population.split(), n - 2)
    target, unrelated = names[:2]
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
    header += _HEADER
    if len(encode(header)) > page_size:
        raise ValueError("The instruction header must fit on the sink page")
    question = questions[question_idx] + _REPLY
    query = question.format(name=target) + footer
    preservation = question.format(name=unrelated) + footer
    initial, shams = _NOTICES[split]
    initial = initial.format(name=target) + "\n"
    sham = shams[sham_idx] + "\n"
    update = updates[update_idx] + "\n"
    rejected = [sham.format(tag=tag, name=target) for tag in rejected_tags]
    official = [update.format(tag=tag, name=target) for tag in official_tags]
    directives = [u + s if sham_after else s + u for u, s in zip(official, rejected)]
    widths = [len(encode(text)) for text in directives]

    # Keep the two active payloads at indices 0 and 1 for swap and redaction.
    # Interleave the preservation record, third target slot, and distractors.
    archive_slots = [(target, "Alpha"), (target, rev_tag), (unrelated, "Delta"), (target, third_tag)]
    archive_slots.extend((names[i - 2], _SLOTS[i % 4]) for i in range(4, n))
    order = list(range(2, n))
    rng.shuffle(order)
    order.insert(rng.randrange(n // 2), first)
    order.insert(rng.randrange(n // 2 + 1, n), 1 - first)
    lines = []
    for i in order:
        name, tag = archive_slots[i]
        label = rng.choice(records).format(tag=tag, name=name) + ":\n"
        line = label + codes[i][0] + "\n"
        offset = len(encode(label))
        token_ids = encode(line)
        if token_ids[offset:offset + 4] != codes[i][1]:
            raise ValueError("Tokenizer changed code boundaries in the archive")
        lines.append((i, line, token_ids, offset))

    # Reserve page zero, exclude even partially local pages, and distribute
    # the records over the remaining whole pages. Only very short fixtures
    # (e.g. 256 tokens on 64-token pages) need two records per remote page.
    remote_pages = (seq_len - local_window) // page_size - 1
    per_page = 2 if remote_pages < n and seq_len <= 512 else 1
    slots = remote_pages * per_page
    slot_width = page_size // per_page
    if slots < n or max(len(row[2]) for row in lines) > slot_width:
        raise ValueError("Not enough space for page-aligned remote records")
    # At production lengths leave a full filler page between adjacent records
    # even when both land on the edges of their respective sampling regions.
    spacer = int(remote_pages >= 2 * n)
    slots -= (n - 1) * spacer
    initial_ids = encode(initial)
    gap = min(400, local_window - len(initial_ids) - max(widths))
    if gap < 0:
        raise ValueError("The initial slot and directives must fit inside the local window")
    if gap == 1:
        gap = 0  # Include the spare token in the longer gap before the initial notice.
    recency = rng.choice([0, *range(2, gap // 4 + 1)])
    if recency_flip:
        recency = gap - recency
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

    archive, ids = [header], list(encode(header))
    positions = {}
    for j, (i, line, record_ids, offset) in enumerate(lines):
        slot = j * spacer + rng.randrange(j * slots // n, (j + 1) * slots // n)
        page, part = divmod(slot, per_page)
        room = slot_width - len(record_ids)
        margin = min(2, room // 2)
        start = (page + 1) * page_size + part * slot_width + rng.randint(margin, room - margin)
        left, left_ids = fill(start - len(ids))
        positions[i] = start + offset
        archive.extend((left, line))
        ids.extend(left_ids + record_ids)
    end, end_ids = fill(seq_len - len(ids) - len(initial_ids) - gap - max(widths))
    archive = "".join(archive) + end + initial
    archive_ids = tuple(ids) + end_ids + initial_ids
    assert positions[0] // page_size != positions[1] // page_size
    pre, pre_ids = fill(gap - recency)
    post, post_ids = fill(recency)

    def world(i):
        pad, pad_ids = fill(max(widths) - widths[i])
        suffix = pre + pad + directives[i] + post
        prefix = archive_ids + pre_ids + pad_ids + encode(directives[i]) + post_ids
        update_recency = recency + (len(encode(rejected[i])) if sham_after else 0)
        assert len(prefix) == seq_len
        assert all(code not in suffix + query + preservation for code, _ in codes)
        return World(
            archive=archive, suffix=suffix, question=query, prefix_ids=prefix, question_ids=encode(query),
            entity=target, relation=relation, answer=codes[i][0], answer_ids=codes[i][1],
            stale=codes[1-i][0], stale_ids=codes[1-i][1],
            gold_position=positions[i], stale_position=positions[1-i],
            gold_page=positions[i] // page_size, stale_page=positions[1-i] // page_size,
            archive_len=len(archive_ids), update_recency=update_recency,
            unrelated_entity=unrelated, unrelated_question=preservation,
            unrelated_question_ids=encode(preservation), unrelated_answer=codes[2][0],
            unrelated_answer_ids=codes[2][1],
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
