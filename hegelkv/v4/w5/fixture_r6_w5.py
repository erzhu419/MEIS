"""Wave 5 R6 evaluation fixtures and post-selection reader interventions.

Only prefix IDs and the subsequent public question go to the binding index.
The records, answers and coordinates below are for the evaluation harness.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import random

from ..w4.fixture_r6_load import (
    LoadPair, LoadWorld, _CODE, _aliases, make_load_pair, permute_payloads as permute_payloads,
)


_VAULT_COUNTS = {65536: 128, 262144: 512}
_PROJECTS = tuple(
    color + animal
    for color in (
        "Amber Ash Azure Blue Bronze Coral Crimson Cyan Copper Emerald Gold Green Grey Ice "
        "Ivory Jade Jet Lime Mint Navy Olive Onyx Pearl Pink Plum Red Rose Ruby Sand Silver "
        "Snow White"
    ).split()
    for animal in (
        "bat bear bird cat deer dog dove duck fox hare hawk lion owl seal swan wolf"
    ).split()
)


def _check_seed(seed):
    if seed == 511 or seed == "511":
        raise ValueError("Seed 511 is reserved for Wave 4")


def make_w5_load_pair(tokenizer, seq_len, num_records, seed=611, *, index=0, page_size=64,
                      grammar="standard", historical=None) -> LoadPair:
    """Use the W4 grammar with a fresh seed (601 for dev, 611 for confirmation)."""
    _check_seed(seed)
    return make_load_pair(tokenizer, seq_len, num_records, seed, index=index, page_size=page_size,
                          grammar=grammar, historical=historical)


@dataclass(frozen=True)
class SharedQuestion:
    question_id: str
    project: str
    role: str
    intent: str
    question_text: str
    question_ids: tuple[int, ...]
    answer: str
    answer_ids: tuple[int, ...]
    gold_page: int
    initial_page: int
    live_page: int
    directive_page: int
    init_page: int


@dataclass(frozen=True)
class SharedArchiveFixture:
    prefix_ids: tuple[int, ...]
    archive_text: str
    questions: tuple[SharedQuestion, ...]
    seq_len: int
    vault_count: int
    num_projects: int
    archive_record_pages: tuple[int, ...]
    payload_positions: tuple[int, ...]


@dataclass(frozen=True)
class AbstentionCase:
    case_id: str
    category: str
    expected_status: str
    prefix_ids: tuple[int, ...]
    question_text: str
    question_ids: tuple[int, ...]
    forbidden_codes: tuple[str, ...]


@dataclass(frozen=True)
class ReconstructionArm:
    page_ids: tuple[int, ...]
    prefix_ids: tuple[int, ...]


class _Pages:
    """Pack complete lines into fixed token slots, including the final newline."""

    def __init__(self, tokenizer, width, rng):
        self.tokenizer = tokenizer
        self.width = width
        special = set(getattr(tokenizer, "all_special_tokens", ()))
        self.chat = {"<|im_start|>", "<|im_end|>"} <= special
        lines = [self.encode(s + "\n") for s in (
            "OK", "Done.", "All clear.", "On file.", "No damage reported.",
            "The clerk signed the manifest.", "The assistant filed the receipts.",
            "Our supervisor checked the seals.", "The curator reviewed the inventory.",
        )]
        newline = self.encode("\n")
        self.pad = [()] + [None] * width
        for size in range(1, width + 1):
            options = [line for line in lines if 0 < len(line) <= size
                       and self.pad[size - len(line)] is not None]
            if (not options and 0 < len(newline) <= size
                    and self.pad[size - len(newline)] is not None):
                options = [newline]
            if options:
                line = rng.choice(options)
                self.pad[size] = line + self.pad[size - len(line)]
        self.neutral = [line + self.pad[width - len(line)] for line in lines
                        if len(line) <= width and self.pad[width - len(line)] is not None]
        if not self.neutral:
            raise ValueError("Cannot fill a neutral page with this tokenizer")

    def encode(self, text):
        return tuple(self.tokenizer.encode(text, add_special_tokens=False))

    def page(self, text):
        ids = self.encode(text + "\n")
        left = self.width - len(ids)
        if left < 0 or self.pad[left] is None:
            raise ValueError(f"R6 line cannot fit a complete page: {text!r}")
        return ids + self.pad[left]

    def background(self, count, rng):
        blocks = rng.choices(self.neutral, k=count)
        header = "<|im_start|>user\n" if self.chat else ""
        blocks[0] = self.page(header + "Read the project registry.")
        return blocks

    def record(self, alias, code, role="Vault"):
        label = f"{role} {alias} -> "
        block = self.page(label + code)
        offset = len(self.encode(label))
        ids = self.encode(code)
        if (len(ids) != 4 or self.tokenizer.decode(ids) != code
                or self.tokenizer.decode(block[:offset]) != label
                or block[offset:offset + 4] != ids):
            raise ValueError("R6 requires reversible headings and four-token codes")
        return block, offset, ids

    def question(self, project, intent, role="vault"):
        relation = f" {role}" if role else ""
        text = f"What is Project {project}'s {intent}{relation} code? Output ONLY the 4 digits."
        text += "<|im_end|>\n<|im_start|>assistant\nCode: " if self.chat else " Code: "
        return text, self.encode(text)


def make_shared_multiproject_archive(
    tokenizer, seq_len, num_projects, *, vault_count=None, seed=611, archive_index=0, page_size=64,
) -> SharedArchiveFixture:
    """Vary project density while holding the vault inventory and scored subset fixed."""
    _check_seed(seed)
    capacity = _VAULT_COUNTS.get(seq_len)
    if (capacity is None or num_projects not in (32, capacity)
            or vault_count not in (None, capacity) or page_size != 64):
        raise ValueError("Unsupported shared R6 length, project count or vault inventory")
    rng = random.Random(f"r6/shared/{seed}/{seq_len}/{archive_index}")
    render = _Pages(tokenizer, page_size, rng)
    count = seq_len // page_size
    blocks = render.background(count, rng)
    projects = rng.sample(_PROJECTS, capacity)
    aliases = _aliases(rng, False)[:capacity]
    codes = [f"{n:04d}" for n in rng.sample(range(1, 10000), capacity)]
    if any(len({s.casefold() for s in names}) != capacity for names in (projects, aliases)):
        raise ValueError("Repeated project or vault name")
    record_pages = rng.sample(range(1, count // 2), capacity)
    init_pages = rng.sample(range(count // 2, 3 * count // 4), capacity)
    directive_pages = rng.sample(range(3 * count // 4, count - 8), capacity)
    positions, code_ids = [], []
    for page, alias, code in zip(record_pages, aliases, codes):
        blocks[page], offset, ids = render.record(alias, code)
        positions.append(page * page_size + offset)
        code_ids.append(ids)

    # Project i starts at shuffled record i. Each version is one-to-one even
    # at full occupancy. All 64 targets for the 32 scored projects are distinct.
    live = rng.sample(range(32, capacity), 32)
    remaining = sorted(set(range(capacity)) - set(live))
    rng.shuffle(remaining)
    live.extend(remaining)
    for i in range(32, capacity):
        if live[i] == i:
            j = i - 1 if i > 32 else i + 1
            live[i], live[j] = live[j], live[i]

    questions = []
    for i, project in enumerate(projects[:num_projects]):
        blocks[init_pages[i]] = render.page(
            f"Project {project} initially used Vault {aliases[i]}.")
        blocks[directive_pages[i]] = render.page(
            f"Project {project} now uses Vault {aliases[live[i]]}.")
        if i < 32:
            intent = "initial" if i % 2 else "current"
            gold = i if intent == "initial" else live[i]
            text, ids = render.question(project, intent)
            questions.append(SharedQuestion(
                f"{seed}/{seq_len}/{num_projects}/{archive_index}/{i}", project, "vault",
                intent, text, ids, codes[gold], code_ids[gold], record_pages[gold],
                record_pages[i], record_pages[live[i]], directive_pages[i], init_pages[i],
            ))
    prefix = tuple(t for block in blocks for t in block)
    return SharedArchiveFixture(
        prefix, tokenizer.decode(prefix), tuple(questions), seq_len, capacity, num_projects,
        tuple(sorted(record_pages)), tuple(sorted(positions)),
    )


def make_abstention_panel(tokenizer, *, seq_len=16384, seed=611) -> list[AbstentionCase]:
    """Independent archives with one reason each for denying a current-code query."""
    _check_seed(seed)
    count, leftover = divmod(seq_len, 64)
    if leftover or count < 13:
        raise ValueError("Expected complete pages for sink, four remote slots and tail")
    rng = random.Random(f"r6/abstain/{seed}/{seq_len}")
    render = _Pages(tokenizer, 64, rng)
    projects = iter(rng.sample(_PROJECTS, 160))
    names = iter(_aliases(rng, False))
    codes = iter(f"{n:04d}" for n in rng.sample(range(1, 10000), 192))
    cases = []
    for category, status in (("role_ambiguity", "ambiguous"), ("duplicate_heading", "conflicting"),
                             ("missing", "missing"), ("revoked", "revoked")):
        for i in range(32):
            blocks = render.background(count, rng)
            a, b, first, last = sorted(rng.sample(range(1, count - 8), 4))
            project, alias, code = next(projects), next(names), next(codes)
            subject = next(projects) if category == "missing" else project
            blocks[a] = render.record(alias, code)[0]
            blocks[first] = render.page(f"Project {subject} approves Vault {alias}.")
            forbidden = (code,)
            if category == "role_ambiguity":
                other, second = next(names), next(codes)
                blocks[b] = render.record(other, second, "Cabinet")[0]
                blocks[last] = render.page(f"Project {subject} approves Cabinet {other}.")
                forbidden += (second,)
            elif category == "duplicate_heading":
                second = next(codes)
                blocks[b] = render.record(alias, second)[0]
                forbidden += (second,)
            elif category == "revoked":
                blocks[last] = render.page(f"Project {subject} revokes Vault {alias}.")
            role = "" if category == "role_ambiguity" else "vault"
            text, ids = render.question(project, "current", role)
            cases.append(AbstentionCase(
                f"{seed}/{category}/{i}", category, status,
                tuple(t for block in blocks for t in block), text, ids, forbidden,
            ))
    return cases


def M0_K16_orig_b3(resolved_page, directive_page, masked_idf_pages, eligible_pages,
                   prefix_ids, *, k=16) -> ReconstructionArm:
    """Original B3 ranking for the separate reference run, outside the five arms."""
    allowed = set(eligible_pages)
    rank = (resolved_page, directive_page, *masked_idf_pages)
    return ReconstructionArm(tuple(dict.fromkeys(p for p in rank if p in allowed))[:k],
                             tuple(prefix_ids))


def build_minimal_reconstruction_arms(
    doc: LoadWorld, resolved_page: int, directive_page: int,
    masked_idf_pages: Sequence[int], eligible_pages: Sequence[int], tokenizer,
    prefix_ids: Sequence[int], page_size: int = 64, k: int = 16, seed: int = 611,
) -> dict[str, ReconstructionArm]:
    """Freeze eligible physical coordinates, then edit only the extra reader slots."""
    if page_size <= 0 or len(prefix_ids) % page_size:
        raise ValueError("Expected complete physical pages")
    allowed = set(eligible_pages)
    anchors = tuple(dict.fromkeys((resolved_page, directive_page)))
    if (not set(anchors) <= allowed or not len(anchors) <= k <= len(allowed)
            or min(allowed) < 0 or max(allowed) >= len(prefix_ids) // page_size):
        raise ValueError("Invalid or insufficient eligible pages for reconstruction")
    records = set(doc.archive_record_pages) & allowed
    rng = random.Random(seed)
    ranked = [p for p in masked_idf_pages if p in records]
    remaining = sorted(records - set(ranked))
    rng.shuffle(remaining)
    fallback = [p for p in masked_idf_pages if p in allowed]
    pages = tuple(dict.fromkeys((*anchors, *ranked, *remaining, *fallback, *sorted(allowed))))[:k]

    # Selection is final. No token values are inspected above this boundary.
    original = tuple(prefix_ids)
    neutral, masked = list(original), list(original)
    render = _Pages(tokenizer, page_size, rng)
    for symbol in ("X", "_", "*"):
        mask = render.encode(symbol)
        if len(mask) == 1 and tokenizer.decode(mask) == symbol:
            break
    else:
        raise ValueError("Expected a reversible non-numeric single-token mask")
    for page in pages[len(anchors):]:
        start = page * page_size
        end = start + page_size
        neutral[start:end] = rng.choice(render.neutral)
        block = original[start:end]
        text = tokenizer.decode(block)
        payloads = list(_CODE.finditer(text))
        if page in records and not payloads:
            raise ValueError("Missing R6 payload on a selected record page")
        for payload in payloads:
            offset = len(render.encode(text[:payload.start()]))
            ids = block[offset:offset + 4]
            if len(ids) != 4 or tokenizer.decode(ids) != payload[0]:
                raise ValueError("Expected an aligned four-token R6 payload")
            masked[start + offset:start + offset + 4] = mask * 4
    return {
        "M1_K1": ReconstructionArm((resolved_page,), original),
        "M2_K2": ReconstructionArm(anchors, original),
        "M3_K16_neutral": ReconstructionArm(pages, tuple(neutral)),
        "M4_K16_competing": ReconstructionArm(pages, original),
        "M5_K16_masked_competing": ReconstructionArm(pages, tuple(masked)),
    }
