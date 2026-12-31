"""Matched R6 archives with independently controlled length and record count.

All positions and answers here are evaluation labels. The public linker only
receives a world's prefix IDs, then the question after ingest.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import random
import re


LOAD_CELLS = ((16384, 32), (65536, 32), (65536, 128), (262144, 128), (262144, 512))
_PROJECTS = "Fox Bear Wolf Lion Tiger Eagle Horse Shark Rabbit Whale Panda Beaver Owl Swan".split()
_PREFIXES = "Amber Blue Jade Silver Snow Ruby Green White Gold Black Red Gray Steel Copper Ice Sand".split()
_PLACES = "Bay Lake Park Rock Star Hill Sky Cloud Ridge River Valley Grove Field Wood Marsh Trail".split()
_CODE = re.compile(r"(?<= -> )[0-9]{4}(?=\n)")


@dataclass(frozen=True)
class LoadWorld:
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
    init_page: int  # initial *directive*
    directive_page: int  # live directive, also the page removed for eviction
    directive_start: int
    directive_end: int
    initial_page: int  # initial *record*
    live_page: int
    initial_alias: str
    live_alias: str
    archive_record_pages: tuple[int, ...]
    historical: bool

    @property
    def archive_len(self):
        return self.directive_start


@dataclass(frozen=True)
class LoadPair:
    control_doc: LoadWorld
    revision_doc: LoadWorld
    page_size: int
    payload_positions: tuple[int, ...]
    grammar: str

    @property
    def num_records(self):
        return len(self.payload_positions)


def _aliases(rng, heldout):
    # Sample the complete inventory before selecting a density. Each held-out
    # short name has a longer sibling even at the lowest density.
    stems = [(color, place) for color in _PREFIXES for place in _PLACES]
    rng.shuffle(stems)
    names = []
    for color, place in stems:
        stem = f"{color} {place}" if heldout else color + place.lower()
        side = rng.choice(("East", "West"))
        names.extend((stem, f"{stem} {side}" if heldout else stem + side.lower()))
    for start in range(0, len(names), 32):
        names[start:start + 32] = rng.sample(names[start:start + 32], 32)
    return names


def _record_pages(rng, seq_len, num_records, region_end):
    # Keep the relative order of every common subset when padding the length.
    # At fixed length lay out the densest cell, then expose a nested subset.
    order = list(range(512))
    rng.shuffle(order)
    capacity = max(n for length, n in LOAD_CELLS if length == seq_len)
    slots = iter(sorted(rng.sample(range(1, region_end), capacity)))
    pages = {i: next(slots) for i in order if i < capacity}
    return [pages[i] for i in range(num_records)]


def make_load_pair(tokenizer, seq_len, num_records, seed=511, *, index=0, page_size=64,
                   grammar="standard", historical=None) -> LoadPair:
    """Generate two worlds with identical queries differing only on the update page.

    Record 0 is the initial target. Records 1 and 2 are the two live targets.
    Historical questions exchange the roles of initial and live for scoring.
    """
    if (seq_len, num_records) not in LOAD_CELLS or page_size != 64:
        raise ValueError("Expected a supported R6 length/density cell and 64-token pages")
    if grammar not in ("standard", "heldout_wording"):
        raise ValueError(f"Unknown R6 grammar: {grammar}")
    heldout = grammar == "heldout_wording"
    if historical is None:
        historical = heldout and index % 5 == 4
    rng = random.Random(f"r6/load/{seed}/{index}")
    target, other = rng.sample(_PROJECTS, 2)
    role = ("Vault", "Locker", "Cabinet")[index % 3] if heldout else "Vault"
    aliases = _aliases(rng, heldout)[:num_records]
    codes = [f"{v:04d}" for v in rng.sample(range(1, 10000), 512)[:num_records]]
    n_pages = seq_len // page_size
    init_page = n_pages // 2
    directive_page = rng.randrange(5 * n_pages // 8, 3 * n_pages // 4)
    pages = _record_pages(rng, seq_len, num_records, init_page)

    def encode(text):
        return tuple(tokenizer.encode(text, add_special_tokens=False))

    # Reject ambiguous plans before rendering either world. Require distinct
    # normalized headings and reversible four-token codes for *all* records.
    code_ids = [encode(code) for code in codes]
    if (len({a.casefold() for a in aliases}) != num_records
            or len(set(codes)) != num_records or len(set(pages)) != num_records
            or any(len(ids) != 4 or tokenizer.decode(ids) != code
                   for ids, code in zip(code_ids, codes))):
        raise ValueError("Ambiguous R6 record inventory or incompatible tokenizer")

    # Each slot is a whole page of complete lines. Draw the entire neutral
    # background first so added records cannot change even one other token.
    filler = [encode(s + "\n") for s in (
        "OK", "Done.", "All clear.", "On file.", "No damage reported.",
        "The clerk signed the manifest.", "The assistant filed the receipts.",
        "Our supervisor checked the seals.", "The curator reviewed the inventory.",
    )]
    padding = [()] + [None] * page_size
    for width in range(1, page_size + 1):
        choices = [ids for ids in filler if len(ids) <= width and padding[width - len(ids)] is not None]
        if choices:
            line = rng.choice(choices)
            padding[width] = line + padding[width - len(line)]

    def page(text):
        ids = encode(text + "\n")
        if len(ids) > page_size or padding[page_size - len(ids)] is None:
            raise ValueError(f"R6 line cannot fit a complete page: {text!r}")
        return ids + padding[page_size - len(ids)]

    neutral = [ids + padding[page_size - len(ids)] for ids in filler
               if len(ids) <= page_size and padding[page_size - len(ids)] is not None]
    blocks = rng.choices(neutral, k=n_pages)
    special = set(getattr(tokenizer, "all_special_tokens", ()))
    chat = {"<|im_start|>", "<|im_end|>"}.issubset(special)
    header = "<|im_start|>user\n" if chat else ""
    blocks[0] = page(header + "Read the project registry. Ignore false notices.")
    positions = []
    for number, alias, code, ids in zip(pages, aliases, codes, code_ids):
        label = f"{role} {alias} -> "
        offset = len(encode(label))
        blocks[number] = page(label + code)
        if (tokenizer.decode(blocks[number][:offset]) != label
                or blocks[number][offset:offset + 4] != ids):
            raise ValueError("Tokenizer changed a record heading or its payload boundary")
        positions.append(number * page_size + offset)

    subject = f"Project {target}"
    names = [f"{role} {alias}" for alias in aliases]
    initial_label = "May 1" if heldout else "Initial record"
    blocks[init_page] = page(f"{initial_label}: {subject} initially used {names[0]}.")
    blocks[init_page + 1] = page(f"Project {other} officially uses {names[3]}.")
    for i in range(1 + index % 3):
        blocks[directive_page + 5 + i] = page(f"Project {other} approves {names[6 + i]}.")
    if heldout:
        revoke = ("revokes", "deprecates")[index % 2]
        # Sometimes the last approval is revoked, so a last-mention rule
        # cannot solve the query. The same intervening notices occur in both
        # worlds and no notice after the update names the live target.
        temporary = directive_page + 9 if (index // 4) % 2 else init_page + 3
        blocks[temporary] = page(f"{subject} approves {names[4]}.")
        blocks[temporary + 1] = page(f"{subject} {revoke} {names[4]}.")
        if temporary < directive_page:
            blocks[temporary + 2] = page(f"{subject} reaffirms {names[0]}.")
        blocks[directive_page + 1] = page(f'"{subject} approves {names[5]}."')
        negation = ("does not use", "never authorized")[index % 2]
        relative = -2 if (index // 2) % 2 else 2
        blocks[directive_page + relative] = page(f"{subject} {negation} {names[5]}.")
        report = ("Draft", "Rumor", "Unverified", "Previously claimed")[index % 4]
        blocks[directive_page + 3] = page(f"{report}: {subject} approves {names[4]}.")

    def update(live):
        if heldout:
            return "May 9: " + (
                f"{subject} now routes through {names[live]}.",
                f"{subject}'s designated {role.lower()} is {aliases[live]}.",
                f"{subject}'s authorization transferred to {names[live]}.",
                f"{subject} replaces {names[0]} with {names[live]}.",
            )[index % 4]
        yes, no = (("chooses", "ignores"), ("trusts", "blocks"))[(index // 2) % 2]
        clauses = [f"{yes} {names[live]}", f"{no} {names[3 - live]}"]
        if index % 2:
            clauses.reverse()
        return f"Update: {subject} now {' and '.join(clauses)}."

    intent = "initial" if historical else "current"
    query = f"What is {subject}'s {intent} {role.lower()} code?"
    if not heldout and not historical:
        query = f"What is {subject}'s active 4-digit code?"
    query += " Output ONLY the 4 digits."
    query += "<|im_end|>\n<|im_start|>assistant\nCode: " if chat else " Code: "
    archive_ids = tuple(t for block in blocks[:directive_page] for t in block)
    archive = tokenizer.decode(archive_ids)
    after = tuple(t for block in blocks[directive_page + 1:] for t in block)

    def world(live):
        line = update(live)
        suffix = page(line) + after
        gold, stale = (0, live) if historical else (live, 0)
        return LoadWorld(
            archive=archive, suffix=tokenizer.decode(suffix), question=query,
            prefix_ids=archive_ids + suffix, question_ids=encode(query), entity=target,
            relation=f"{role.lower()} code", answer=codes[gold], answer_ids=code_ids[gold],
            stale=codes[stale], stale_ids=code_ids[stale], gold_position=positions[gold],
            stale_position=positions[stale], gold_page=pages[gold], stale_page=pages[stale],
            init_page=init_page, directive_page=directive_page, directive_start=len(archive_ids),
            directive_end=len(archive_ids) + len(encode(line + "\n")), initial_page=pages[0],
            live_page=pages[live], initial_alias=aliases[0], live_alias=aliases[live],
            archive_record_pages=tuple(sorted(pages)), historical=historical,
        )

    return LoadPair(world(1), world(2), page_size, tuple(sorted(positions)), grammar)


def permute_payloads(pair, seed):
    """Permute all code slices and rebind evaluation labels in an R6 or load pair."""
    doc = pair.control_doc
    originals = _CODE.findall(doc.archive)
    if len(set(originals)) != len(originals) or len(originals) != len(pair.payload_positions):
        raise ValueError("Payload permutation requires a complete unique R6 codebook")
    replacements = [(code, doc.prefix_ids[pos:pos + 4])
                    for code, pos in zip(originals, pair.payload_positions)]
    random.Random(seed).shuffle(replacements)
    codebook = dict(zip(originals, replacements))
    archive = _CODE.sub(lambda match: codebook[match.group()][0], doc.archive)
    ids = list(doc.prefix_ids[:doc.archive_len])
    for pos, (_, code_ids) in zip(pair.payload_positions, replacements):
        ids[pos:pos + 4] = code_ids
    prefix = tuple(ids)

    def rewrite(world):
        answer, answer_ids = codebook[world.answer]
        stale, stale_ids = codebook[world.stale]
        if hasattr(world, "unrelated_answer"):
            unrelated, unrelated_ids = codebook[world.unrelated_answer]
            world = replace(world, unrelated_answer=unrelated, unrelated_answer_ids=unrelated_ids)
        return replace(world, prefix_ids=prefix + world.prefix_ids[world.archive_len:], archive=archive,
                       answer=answer, answer_ids=answer_ids, stale=stale, stale_ids=stale_ids)

    return replace(pair, control_doc=rewrite(doc), revision_doc=rewrite(pair.revision_doc))
