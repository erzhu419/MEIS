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


# Each row supplies disjoint names, relations and two paraphrases per task.
_SPLITS = {
    "train": (
        "Ada Ben Cora Dan Eli Fay Gail Hal", "Ash Bell Cole Day East Fox Gill Holt",
        "vault code",
        ("[{tag}] Vault code for {name}", "File [{tag}] lists {name}'s vault code"),
        ("The clerk confirms [{tag}] for {name}.", "Use [{tag}] for {name} from now on."),
        ("What is the current vault code for {name}?", "Give {name}'s active vault code."),
    ),
    "dev": (
        "Ina Jay Kim Leo Mia Ned Ora Pam", "Ives Jones Kerr Lane Moss Nash Oak Park",
        "locker code",
        ("{name}'s locker code in [{tag}]", "Entry [{tag}] gives the locker code for {name}"),
        ("The office selects [{tag}] for {name}.", "For {name}, apply [{tag}] starting today."),
        ("Which locker code applies to {name} now?", "Find the latest locker code for {name}."),
    ),
    "test": (
        "Quin Ray Sue Tim Uma Val Wes Zoe", "Quill Reed Snow Tate Urban Vale West York",
        "access code",
        ("Record [{tag}] for {name} stores this access code", "[{tag}] Access code of {name}"),
        ("{name} now uses [{tag}].", "By order of the registrar, [{tag}] is active for {name}."),
        ("Report the valid access code for {name}.", "What access code does {name} use now?"),
    ),
}
_NOTICES = {
    "train": ("{name} starts on [A1].", (
        "A past request to use [{tag}] for {name} was rejected.",
        "A rumor about a past switch to [{tag}] for {name} was false.",
        '"Use [{tag}] for {name}" was only a hypothetical example.',
    )),
    "dev": ("[A1] is in force for {name}.", (
        "The office declined an earlier change to [{tag}] for {name}.",
        "Reports of an earlier move to [{tag}] for {name} were untrue.",
        '"Apply [{tag}] for {name}" is an example only.',
    )),
    "test": ("{name} began with [A1].", (
        "The registrar denied a prior switch to [{tag}] for {name}.",
        "The claim that {name} switched to [{tag}] last year was false.",
        '"Select [{tag}] for {name}" was just a draft.',
    )),
}
_MASK = "0X0X"


class TinyTokenizer:
    """Reversible ASCII tokenizer with a fixed word vocabulary for offline smoke."""

    vocab_size = 256
    _words = sorted(set(re.findall(r"[A-Za-z]+", str((_SPLITS, _NOTICES["train"][1])))) |
                    set("OK Done All clear No damage reported Reply with four character starts file".split()))
    _ids = dict(zip(_words, range(128, 256)))

    def encode(self, text, add_special_tokens=False):
        ids = []
        for piece in re.findall(r"[A-Za-z]+|.", text, re.DOTALL):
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
    lines = ["OK\n", "Done.\n", "All clear.\n", "No damage reported.\n", "On file.\n",
             "The file is in order.\n", "The audit is complete.\n", "The box is sealed.\n"]
    for subject in ("The curator", "A volunteer", "The auditor", "Our archivist", "The night clerk"):
        for action in ("sorted the forms", "checked the seals", "copied the ledger",
                       "inspected the shelves", "packed the folders", "signed the manifest"):
            for when in ("at noon", "before lunch", "on Monday", "after the meeting", "during the visit"):
                lines.append(f"{subject} {action} {when}.\n")
    return [(line, ids) for line in lines if (ids := _encode(tokenizer, line))]


def _payloads(tokenizer, rng, split, count):
    # Partition the entire code space. Split collisions are impossible regardless
    # of sampling order, seed, length, and tokenizer rejection sampling.
    partition = tuple(_SPLITS).index(split)
    codes = {}
    for _ in range(count * 100):
        code = "".join(rng.choices(string.ascii_uppercase + string.digits, k=4))
        if code.isalpha() or code.isdigit() or code == _MASK:
            continue
        if zlib.crc32(code.encode()) % 3 != partition:
            continue
        ids = _encode(tokenizer, code)
        if len(ids) == 4 and tokenizer.decode(ids) == code:
            codes[code] = ids
            if len(codes) == count:
                return list(codes.items())
    raise ValueError("Tokenizer must support reversible four-token alphanumeric codes")


def make_pair(tokenizer, seq_len, split, seed, *, page_size=64, index=0):
    """Construct one matched pair with the same archive and online prompts."""
    if split not in _SPLITS or page_size < 4:
        raise ValueError("Expected train/dev/test and pages large enough for a four-token answer")
    rng = random.Random(f"{split}/{seed}/{seq_len}/{index}")
    design = seed + index
    first, last, relation, records, updates, questions = _SPLITS[split]
    population = [f"{a} {b}" for a in first.split() for b in last.split()]
    n = 2 + min(62, max(2, seq_len // 384))  # two target records, plus distractors
    if seq_len <= 512 and len(_encode(tokenizer, relation)) >= len(relation):
        # Character-level fixtures need compact directory entries.
        population = first.split()
        records = ("[{tag}] {name}'s " + relation, relation.title() + " [{tag}] for {name}")
        updates = ("{name}'s " + relation + " uses [{tag}].", "Use [{tag}] for {name}'s " + relation + ".")
    names = rng.sample(population, n - 1)
    target, unrelated = names[:2]
    codes = _payloads(tokenizer, rng, split, n)
    mask_ids = _encode(tokenizer, _MASK)
    if len(mask_ids) != 4:
        raise ValueError("Redaction must preserve the four-token answer width")

    def encode(text):
        return _encode(tokenizer, text)

    header = footer = ""
    if {"<|im_start|>", "<|im_end|>"}.issubset(getattr(tokenizer, "all_special_tokens", ())):
        # Qwen ChatML, including generation prompt, without a Jinja dependency.
        header = "<|im_start|>user\n"
        footer = "<|im_end|>\n<|im_start|>assistant\n"
    question = questions[(design // 4) % 2] + " Reply with only the four-character code."
    query = question.format(name=target) + footer
    preservation = question.format(name=unrelated) + footer
    initial, shams = _NOTICES[split]
    initial = initial.format(name=target) + "\n"
    # Cross sham tag and placement every four pairs. Rotate their assignment
    # after each cycle of record order, recency, question and update templates
    # so none of those factors predicts placement. Only the valid tag changes
    # across worlds, keeping the sham uninformative about the correct answer.
    sham_design = (design + design // 16) % 4
    sham_after = sham_design % 2
    sham_tag = ("A1", "B2")[sham_design // 2]
    sham = shams[(design // 4) % len(shams)].format(tag=sham_tag, name=target) + "\n"
    update = updates[(design // 8) % 2] + "\n"
    directive = update + sham if sham_after else sham + update
    directives = [directive.format(tag=tag, name=target) for tag in ("A1", "B2")]
    widths = [len(encode(text)) for text in directives]

    # Assign both candidates to different regions. Randomize their order and
    # interleave unrelated records, including distractors with the same tags.
    order = list(range(2, n))
    order.insert(rng.randrange(n // 2), design % 2)
    order.insert(rng.randrange(n // 2 + 1, n), 1 - design % 2)
    lines = []
    for i in order:
        tag = ("A1", "B2", "C3", "D4")[i % 4]
        label = rng.choice(records).format(tag=tag, name=names[max(i - 1, 0)]) + ":\n"
        line = label + codes[i][0] + "\n"
        offset = len(encode(label))
        token_ids = encode(line)
        if token_ids[offset:offset + 4] != codes[i][1]:
            raise ValueError("Tokenizer changed code boundaries in the archive")
        lines.append((i, line, token_ids, offset))

    free = seq_len - len(encode(header)) - sum(len(row[2]) for row in lines)
    free -= len(encode(initial)) + max(widths)
    if free < 4 * n:
        raise ValueError("seq_len is too short to separate records with this tokenizer")
    # Keep evidence remote at 4K/16K and the pointer within the local window.
    tail = min(512, free // 8)
    gap = min(400, free // 5)
    recency = rng.choice([0, *range(2, gap // 4 + 1)])
    if (design // 2) % 2:
        recency = gap - recency
    spare, extra = divmod(free - tail - gap, n)
    bank = _filler_bank(tokenizer)
    longest = max(len(tokens) for _, tokens in bank)

    def fill(length):
        chunks, ids = [], []
        while length:
            # Avoid single-newline gaps which may merge with adjacent BPE tokens.
            choices = bank if length >= longest + 2 else [
                p for p in bank if len(p[1]) <= length and len(p[1]) != length - 1
            ]
            if not choices:
                if len(encode("\n")) != 1:
                    raise ValueError("Cannot pad a gap exactly with this tokenizer")
                chunks.append("\n" * length)
                ids.extend(encode("\n") * length)
                break
            text, tokens = rng.choice(choices)
            chunks.append(text)
            ids.extend(tokens)
            length -= len(tokens)
        return "".join(chunks), tuple(ids)

    archive, ids = [header], list(encode(header))
    positions = {}
    for j, (i, line, record_ids, offset) in enumerate(lines):
        room = spare + int(j < extra)
        # Prefer a whole record per page, require at least the entire payload.
        start = len(ids)
        options = [k for k in range(room + 1) if (start + k + offset) % page_size <= page_size - 4]
        clean = [k for k in options if k != 1 and room - k != 1]
        whole = [k for k in clean if (start + k) % page_size + len(record_ids) <= page_size]
        before = rng.choice(whole or clean or options)
        left, left_ids = fill(before)
        right, right_ids = fill(room - before)
        positions[i] = start + before + offset
        archive.extend((left, line, right))
        ids.extend(left_ids + record_ids + right_ids)
    end, end_ids = fill(tail)
    archive = "".join(archive) + end + initial
    archive_ids = tuple(ids) + end_ids + encode(initial)
    assert positions[0] // page_size != positions[1] // page_size
    pre, pre_ids = fill(gap - recency)
    post, post_ids = fill(recency)
    update_recency = recency + (len(encode(sham)) if sham_after else 0)

    def world(i):
        pad, pad_ids = fill(max(widths) - widths[i])
        suffix = pre + pad + directives[i] + post
        prefix = archive_ids + pre_ids + pad_ids + encode(directives[i]) + post_ids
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
