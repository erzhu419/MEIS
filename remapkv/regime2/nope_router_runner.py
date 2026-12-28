"""Isolated layer-12 routing, single-page generation and intervention ledger.

For a complete offline canary run
    python -m remapkv.regime2.nope_router_runner --model-path tiny \
        --check-prompt-oracle --crossed-eval --out-json /tmp/nope.json

Local Qwen weights use layer 12 and a 4K training panel by default. Set
--eval-legacy for the frozen 4K benchmark and --eval-16k-pairs for length
transfer, including crossed quartets when --crossed-eval is enabled.
All panels share the trained routers and copy reader. Use --check-prompt-oracle alone to
evaluate the two frozen prompts before training. Both generation endpoints
always use the same routed page. In prompt mode copy_gen uses the appended
instruction instead of the stateless adapter.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import sys
import time

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from remapkv.regime2 import stage0a_benchmark as bench
from remapkv.regime2.nope_router import (
    ROUTER_ARMS, NoPEPageRouter, copy_shared_init, param_count_breakdown, shared_init_sha256,
)
from remapkv.regime2.rope_adapter import Prefix, RopeAdapter, hash_prefix_kv
from remapkv.regime2.stage0a_runner import _ids, _load, _worlds


_COPY_INSTRUCTION = (
    "The retrieved record contains the active code for the requested project. "
    "Copy its four-digit code exactly. Output four digits only."
)


def _sha(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# Vocabulary is filtered in the actual directive context (one leading space).
# Keep the additional tiny tokens private to this runner and append them so
# every original token retains its ID, including in legacy pairs.
_EXTRA_PROJECTS = """
Vienna Dublin Detroit Memphis Cleveland Pittsburgh Madrid Manchester York Sydney Barcelona Orlando
Shanghai Delhi Milan Beijing Tokyo Seoul Prague Moscow Glasgow Birmingham Istanbul Edinburgh
Rome Brussels Venice Amsterdam Budapest Warsaw Mumbai Cairo Ottawa Montreal Vancouver Lisbon Athens
Munich Stockholm Oslo Newcastle Leeds Valencia Florida Alabama Alaska Montana Idaho Indiana Colorado
Maine Nevada Minnesota Carolina Virginia Kansas Missouri Philadelphia Wales Portugal Poland Austria
Ireland Korea Vietnam Thailand Dubai Argentina Indonesia Colombia Belgium Hungary Ukraine Turkey
Egypt Switzerland Denmark Finland Pakistan Greece Romania Norway Taiwan Iran Nepal Jordan Peru Chile
Malaysia Costa Bangladesh Jamaica Louisiana Utah Pennsylvania Maryland Ohio Oregon Dakota Iowa
Arkansas Wisconsin Oklahoma Kentucky Tennessee Hawaii Rhode Brighton Richmond Charlotte Tampa Vegas
Brooklyn Madison Oakland Diego Cambridge Oxford Springfield Hampton Newark Orleans Malta Qatar Naples
""".split()
_EXTRA_VAULTS = """
Anchor Arch Arrow Atlas Beam Block Bond Bone Branch Brand Bridge Bucket Bundle Cargo Cart Castle
Cell Chain Chair Channel Chart Circle Club Coach Coin Column Core Corner Council Court Cover Crypt
Cube Curve Cycle Dam Deck Dice Disc Disk Dock Door Draft Draw Dream Drink Drive Drop Edge Engine
Epoch Equal Error Essay Ether Event Factor Factory Fault Figure Film Filter Flight Float Floor Flow
Focus Fold Font Forge Form Fort Forum Fuel Fuse Gallery Game Gate Gear Gene Genre Ghost Gift Glyph
Goal Grace Grade Grand Grant Graph Grid Group Guard Guest Guide Guild Hall Hand Handle Head Heap Heart
Heat Hero Hex Hint Hip Home Hook Hope Host Hotel Hour House Hover Hub Icon Image Input Jack Jar Jet
Job Joint Journal Joy Judge Jump June Junior Kernel Key Kick Kid Kin Kind King Kit Knife Knight Lady
Land Lane Launch Layer League Leap Leg Legend Lens Life Light Limit Link Liquid Load Loan Lock Logic
Logo Loop Lord Love Luck Machine Macro Magic Mail Maker Manual March Margin Mark Market Mart Marvel
Mass Mat Match Mate Matrix Mayor Mean Measure Media Memo Memory Menu Metal Meter Method Metric Metro
Mill Mind Mine Minute Mix Mob Mobile Mode Model Moment Money Month Moon Motion Motor Movie Music
Nation Nature Net Network Node Noise North Nova Number
""".split()
_CONTAINERS = "Cabinet Box Case Drawer Bin Room Book Bank Safe Folder Unit Chest".split()
_TRAIN_VERBS = (
    *bench._VERBS["train"], ("picks", "skips"), ("uses", "dumps"), ("takes", "leaves"),
    ("holds", "loses"), ("favors", "bans"), ("backs", "cuts"), ("claims", "quits"),
    ("grants", "denies"), ("accepts", "refuses"), ("saves", "deletes"),
    ("includes", "removes"), ("supports", "opposes"), ("wants", "hates"), ("loves", "fears"),
)
_FAMILIES = {
    "train": (("Registry note", "uses"), ("Baseline map", "holds"), ("File entry", "keeps"),
              ("Log start", "tracks"), ("Archive index", "links"), ("Status table", "owns"),
              ("Record sheet", "reads"), ("Current list", "runs")),
    "dev": (("Opening log", "references"), ("Roster entry", "accesses")),
    "test": (("Starting index", "follows"), ("Master ledger", "queries")),
}


class TinyTokenizer(bench.TinyTokenizer):
    """Fixed offline vocabulary large enough for the full exchangeable design."""

    _extra = _EXTRA_PROJECTS + _EXTRA_VAULTS + _CONTAINERS + [c.lower() for c in _CONTAINERS]
    _extra += re.findall("[A-Za-z]+", str((_TRAIN_VERBS, _FAMILIES)))
    # "ledger" also occurs in the original filler bank. Preserve its ASCII
    # encoding so the exact same filler lines fit all legacy gaps.
    _extra.remove("ledger")
    _words = bench.TinyTokenizer._words + sorted(
        {prefix + word for word in _extra for prefix in ("", " ")} - set(bench.TinyTokenizer._words))
    vocab_size = 128 + len(_words)
    _ids = dict(zip(_words, range(128, vocab_size)))


def _manifest(tok, projects, vaults, containers, verbs, templates, **metadata):
    words = [*projects, *vaults, *containers, *(w for pair in verbs for w in pair)]
    ids = {}
    for word in words:
        token, = bench._encode(tok, " " + word)
        ids[word] = token
    if len(set(ids.values())) != len(words) or len(set(map(str.casefold, words))) != len(words):
        raise ValueError("Duplicate word or token ID in split")
    data = dict(projects=projects, vaults=vaults, containers=containers,
                verbs=[list(v) for v in verbs], templates=templates, token_ids=ids, **metadata)
    return dict(data, sha256=_sha(data))


def build_legacy_manifests(tok):
    """Describe the unchanged Stage 0A generator used for legacy pairs."""
    return {
        split: _manifest(tok, names.split(), list(bench._VAULTS[split]), [container],
                         bench._VERBS[split], [bench._INITIAL, bench._REVERSED_INITIAL],
                         label=label, notices=[list(pair) for pair in bench._NOTICES[split]])
        for split, (names, container, label) in bench._SPLITS.items()
    }


@lru_cache(maxsize=8)
def build_manifests(tok):
    """Return canonical vocabulary, initial templates and their per-split digests."""
    bank = bench._filler_bank(tok)
    text = (bench._HEADER + bench._QUESTION + " Code Update now and " + _COPY_INSTRUCTION
            + "".join(line for line, _ in bank))
    blocked = set(re.findall("[a-z]+", text.lower()))
    blocked_ids = {i for _, tokens in bank for i in tokens}
    # Include words at both the beginning and interior of a line.
    for word in set(re.findall("[A-Za-z]+", text)):
        blocked_ids.update(bench._encode(tok, word))
        blocked_ids.update(bench._encode(tok, " " + word))

    def valid(word):
        ids = bench._encode(tok, " " + word)
        return (word.casefold() not in blocked and len(ids) == 1 and ids[0] not in blocked_ids
                and tok.decode(ids) == " " + word)

    manifests = {}
    # The original 731-ID smoke fixture has no spare words. Its smaller
    # vocabulary remains usable by callers with an existing frozen tiny model.
    compact = isinstance(tok, bench.TinyTokenizer) and not isinstance(tok, TinyTokenizer)
    for split in ("dev", "test", "train"):
        names, container, label = bench._SPLITS[split]
        projects, vaults = names.split(), list(bench._VAULTS[split])
        containers, verbs = [container], list(bench._VERBS[split])
        families = _FAMILIES[split]
        if compact:
            families = [(f"{label} {i}", "uses") for i in range(len(families))]
        elif split == "train":
            projects = list(filter(valid, projects + _EXTRA_PROJECTS))[:120]
            vaults = list(filter(valid, vaults + _EXTRA_VAULTS))[:190]
            containers = list(filter(valid, _CONTAINERS))[:10]
            verbs = [pair for pair in _TRAIN_VERBS if all(map(valid, pair))][:12]
            if tuple(map(len, (projects, vaults, containers, verbs))) != (120, 190, 10, 12):
                raise ValueError("Tokenizer cannot support the broad disjoint train vocabulary")
        templates = [
            f"{title}: Project {{a}} {verb} {{c}} {{va}}. Project {{b}} {verb} {{c}} {{vb}}.\n"
            for title, verb in families
        ]
        manifests[split] = _manifest(tok, projects, vaults, containers, verbs, templates)
        ids = manifests[split]["token_ids"]
        if not all(map(valid, ids)):
            raise ValueError(f"{split} contains a reserved, overlapping or multi-token word")
        blocked.update(map(str.casefold, ids))
        blocked_ids.update(ids.values())
    return manifests


@dataclass(frozen=True)
class CrossedWorld:
    prefix_ids: tuple[int, ...]
    entities: tuple[str, ...]
    question_ids: tuple[tuple[int, ...], ...]
    gold_pages: tuple[int, ...]
    answers: tuple[str, ...]


@dataclass(frozen=True)
class CrossedQuartet:
    worlds: tuple[CrossedWorld, ...]
    init_page: int
    directive_pages: tuple[int, int]  # indexed by entity, not chronology
    payload_positions: tuple[int, ...]
    page_size: int
    mask_ids: tuple[int, ...]


def make_exchangeable_pair(tok, seq_len, split, seed, index=0, *, page_size=None,
                           local_window=None) -> bench.Pair:
    """R1. Reuse the Stage 0A balanced design and its archive-order strata."""
    return _make_document(tok, seq_len, split, seed, index, page_size, local_window, crossed=False)


def make_crossed_quartet(tok, seq_len, split, seed, index=0, *, page_size=None,
                         local_window=None) -> CrossedQuartet:
    """R2. The four interventions are ordered (0,0), (1,0), (0,1), (1,1)."""
    return _make_document(tok, seq_len, split, seed, index, page_size, local_window, crossed=True)


def _make_document(tok, seq_len, split, seed, index, page_size, local_window, *, crossed):
    manifest = build_manifests(tok)[split]
    rng = random.Random(f"exchangeable/{crossed}/{split}/{seed}/{seq_len}/{index}")
    if local_window is None:
        local_window = bench.default_local_window(seq_len)
    if page_size is None:
        page_size = 32 if seq_len - local_window < (13 if crossed else 6) * 64 else 64
    n = 9 if crossed else min(32, max(6, seq_len // 256))
    latest = (seq_len - max(local_window, 1024 if seq_len >= 4096 else 0)) // page_size - 1
    packed = latest < n + 2
    updates = 2 if crossed else 1
    if (crossed and latest < 12) or latest < 5 or (packed and n != 6):
        raise ValueError("Need sufficient remote pages for records, initial bindings and updates")
    init = 4 if packed else min(latest - updates, max(n + 1, 9 * seq_len // (16 * page_size) - 1))
    far = min(latest - updates + 1, max(init + 1, 5 * seq_len // (8 * page_size)))
    near = min(latest, max(far, (3 * seq_len // 4 - bench._PAGE_INSET) // page_size))
    if crossed:
        pages = sorted(rng.sample(range(1, init), n))
        order = rng.sample(range(n), n)
        initial_order = rng.sample(range(3), 3)
        directive_pages = tuple(rng.sample((far, max(near, far + 1)), 2))
        template = rng.choice(manifest["templates"])
    else:
        cell = bench._design_cell(split, seed, seq_len, index)
        strata = bench._archive_strata(split, seed, seq_len, index // 32, packed)[cell]
        pages, order = bench._archive_layout(rng, n, init - 1, packed, cell, strata, int(seq_len >= 4096))
        initial_order = (0, 1) if cell.init_first else (1, 0)
        directive_pages = (near if cell.near_far else far,)
        # Every family occurs equally often with each order per block of 32.
        block = bench._design_block(split, seed, seq_len, index // 32)
        rank = sum(c.init_first == cell.init_first for c in block[:index % 32])
        families = manifest["templates"].copy()
        random.Random(f"families/{split}/{seed}/{seq_len}/{index // 32}/{cell.init_first}").shuffle(families)
        template = families[rank % len(families)]

    entities = tuple(rng.sample(manifest["projects"], updates + 1))
    vaults = rng.sample(manifest["vaults"], n)
    container = rng.choice(manifest["containers"])
    codes = bench._payloads(tok, rng, split, n)
    mask = bench._encode(tok, bench._MASK)
    if len(mask) != 4:
        raise ValueError("Need one token per code digit")

    def encode(text):
        return bench._encode(tok, text)

    special = set(getattr(tok, "all_special_tokens", ()))
    special.update(str(t) for t in getattr(tok, "added_tokens_decoder", {}).values() if t.special)
    chat = {"<|im_start|>", "<|im_end|>"}.issubset(special)
    header = ("<|im_start|>user\n" if chat else "") + bench._HEADER.format(container=container.lower())
    footer = "<|im_end|>\n<|im_start|>assistant\nCode: " if chat else " Code: "
    questions = tuple(bench._QUESTION.format(name=name) + footer for name in entities)
    qids = tuple(map(encode, questions))
    ids = list(encode(header))
    if len(ids) > page_size:
        raise ValueError("Header exceeds sink page")

    def fill_to(position):
        if position < len(ids):
            raise ValueError("Overlapping document segments")
        ids.extend(bench._fill(tok, position - len(ids), rng)[1])

    positions = [0] * n
    width = page_size // (2 if packed else 1)
    for j, i in enumerate(order):
        start = pages[j] * page_size + (j % 2 * width if packed else 0)
        fill_to(start + bench._PAGE_INSET)
        label = f"{container} {vaults[i]} -> "
        positions[i] = len(ids) + len(encode(label))
        ids.extend(encode(label + codes[i][0] + "\n"))
        if len(ids) > start + width or tuple(ids[positions[i]:positions[i] + 4]) != codes[i][1]:
            raise ValueError("Archive record or payload crosses a token boundary")
    payloads = tuple(sorted(positions))
    gold = tuple(pos // page_size for pos in positions)
    fill_to(init * page_size + bench._PAGE_INSET)
    title, _, clauses = template.partition(": ")
    clause = clauses.partition(". ")[0]
    initial = title + ": " + " ".join(
        clause.format(a=entities[i], c=container, va=vaults[3 * i]) + "." for i in initial_order) + "\n"
    init_start = len(ids)
    ids.extend(encode(initial))
    initial_span = (init_start, len(ids))
    if len(ids) > (init + 1) * page_size:
        raise ValueError("Initial binding exceeds one page")

    # Place the control texts first and splice only equal-width directive
    # tokens for the other worlds. Every filler and record stays bitwise fixed.
    directives = {}
    for i in sorted(range(updates), key=directive_pages.__getitem__):
        page = directive_pages[i]
        fill_to(page * page_size)
        if crossed:
            verbs = rng.choice(manifest["verbs"])
            approved_first = rng.randrange(2)
            active = (3 * i + 1, 3 * i + 2)
            # Swap roles within one unordered pair, never exposing the initial binding.
            rejected = (3 * i + 2, 3 * i + 1)
        else:
            verbs = (rng.choice(manifest["verbs"]) if split == "train"
                     else manifest["verbs"][cell.update_idx])
            approved_first = cell.approved_first
            active = (0, 1)
            rejected = (2, 2) if cell.same_rejected else (1, 0)
        notice = bench._templates(container, *verbs)[1 - approved_first]
        texts = [notice.format(name=entities[i], off=vaults[a], rej=vaults[b])
                 for a, b in zip(active, rejected)]
        ctrl, rev = map(encode, texts)
        if len(ctrl) != len(rev) or len(ctrl) + bench._PAGE_INSET > page_size:
            raise ValueError("Need equal-width interventions that fit one page")
        offset = page_size - len(ctrl) if not crossed and far == near and cell.near_far else bench._PAGE_INSET
        fill_to(page * page_size + offset)
        start = len(ids)
        ids.extend(ctrl)
        end = len(ids)
        directives[i] = (start, end, rev)
        fill_to((page + 1) * page_size)
    fill_to(seq_len)

    if crossed:
        worlds = []
        for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
            prefix = ids.copy()
            for i, bit in enumerate((a, b)):
                lo, hi, revision = directives[i]
                if bit:
                    prefix[lo:hi] = revision
            active = (1 + a, 4 + b, 6)
            worlds.append(CrossedWorld(tuple(prefix), entities, qids, tuple(gold[j] for j in active),
                                       tuple(codes[j][0] for j in active)))
        return CrossedQuartet(tuple(worlds), init, directive_pages, payloads, page_size, mask)

    lead = start + len(encode(bench._LEAD.format(name=entities[0])))
    boundary = start + len(encode(texts[0].partition(" and ")[0]))
    first = (lead, boundary)
    second = (boundary + len(encode(" and")), end - len(encode(".\n")))
    confirmed, denied = (first, second) if approved_first else (second, first)
    archive = tok.decode(ids[:start])

    def world(bit):
        prefix = tuple(ids[:start]) + (rev if bit else ctrl) + tuple(ids[end:])
        return bench.World(
            archive=archive, suffix=tok.decode(prefix[start:]), question=questions[0],
            prefix_ids=prefix, question_ids=qids[0], entity=entities[0], relation=f"{container.lower()} code",
            answer=codes[bit][0], answer_ids=codes[bit][1],
            stale=codes[1 - bit][0], stale_ids=codes[1 - bit][1],
            gold_position=positions[bit], stale_position=positions[1 - bit],
            gold_page=gold[bit], stale_page=gold[1 - bit], archive_len=start, update_recency=seq_len - confirmed[1],
            directive_page=page, directive_start=start, directive_end=end,
            confirmed_span=confirmed, rejected_span=denied, initial_span=initial_span, init_page=init,
            candidate_pages=tuple(sorted(gold[:3])), unrelated_candidate_pages=tuple(sorted(gold[3:6])),
            unrelated_gold_page=gold[3], archive_record_pages=tuple(sorted(set(gold))),
            unrelated_entity=entities[1], unrelated_question=questions[1], unrelated_question_ids=qids[1],
            unrelated_answer=codes[3][0], unrelated_answer_ids=codes[3][1],
        )

    return bench.Pair(world(0), world(1), mask, split, page_size, payloads)


# Model and evaluation

_NAMESPACES = ("cache", "train_order", "copy_reader", "eval_4k", "eval_16k", "crossed", "crossed_16k",
               "rebind", "validation", "backbone", "master_init")


def namespace_seed(seed, namespace):
    raw = hashlib.sha256(f"nope/{seed}/{namespace}".encode()).digest()
    return int.from_bytes(raw[:8], "big") >> 1


def epoch_indices(n_cache, seed):
    """An uninterrupted stream of independent permutations, including partial epochs."""
    if n_cache <= 0:
        raise ValueError("empty training cache")
    rng = random.Random(seed)
    while True:
        order = list(range(n_cache))
        rng.shuffle(order)
        yield from order


def _weights_sha(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def _clock(device):
    """Measure completed work, including asynchronous CUDA kernels."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _pair(args, reader, tok, length, split, seed, index):
    make = bench.make_pair if args.protocol == "legacy" else make_exchangeable_pair
    return make(tok, length, split, seed, index=index, page_size=reader.page_size,
                local_window=reader.local_window)


def _question(tok, world, unrelated=False, prompt=False):
    if not prompt:
        return world.unrelated_question_ids if unrelated else world.question_ids
    name = world.unrelated_entity if unrelated else world.entity
    original = world.unrelated_question if unrelated else world.question
    return _with_instruction(tok, name, original)


def _with_instruction(tok, name, original):
    user = bench._QUESTION.format(name=name)
    if not original.startswith(user):
        raise AssertionError("could not locate the question before the assistant turn")
    return bench._encode(tok, user + " " + _COPY_INSTRUCTION + original[len(user):])


def _remote(reader, length):
    return (length - reader.local_window + reader.page_size - 1) // reader.page_size


def _neutral_host(reader, tok, pair):
    # A single physical KV cache serves both worlds and all interventions.
    c, r = _worlds(bench.make_neutral_directive_pair(pair, tok))
    if c.prefix_ids != r.prefix_ids or c.unrelated_question_ids != r.unrelated_question_ids:
        raise AssertionError("neutral host or unrelated prompt differed between worlds")
    return reader.prefill(_ids(c.prefix_ids, reader.backbone.device))


@contextmanager
def _audit(host: Prefix):
    before = hash_prefix_kv(host.prefix_kv)
    try:
        yield before
    finally:
        if hash_prefix_kv(host.prefix_kv) != before:
            raise AssertionError("historical prefix KV mutated during evaluation")


def _access(reader, host, page, excluded):
    """Restrict every adapted layer to the requested remote page, sink and tail."""
    n = _remote(reader, host.writer_hidden.size(1))
    if reader.top_k != 1 or page in excluded or not 0 < page < n:
        raise AssertionError("invalid single-page selection or directive leak")
    if reader.arm == "oracle_evidence":
        forced = torch.tensor([page], device=host.writer_hidden.device)
        return dict(oracle_pages=forced, excluded_pages=excluded)
    # The trainable stateless reader has no forced-page API.
    return dict(excluded_pages=tuple(p for p in range(1, n) if p != page))


def _check_pages(output, page, reader):
    selected = output.selected_pages
    if (not selected or len(selected) != len(reader.backbone.model.layers)
            or any(p.numel() == 0 or p.size(-1) != 1 for p in selected.values())):
        raise AssertionError("single-page attention must cover every decoder layer")
    return torch.cat([p.reshape(-1) for p in selected.values()]).eq(page).all()


@torch.no_grad()
def _decode(reader, host, q_ids, page, excluded):
    options = _access(reader, host, page, excluded)
    tokens = _ids(q_ids, host.writer_hidden.device)
    past, generated, checks = None, [], []
    for _ in range(4):
        out = reader(host, tokens, online_kv=past, logits_to_keep=1, **options)
        checks.append(_check_pages(out, page, reader))
        tokens = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        generated.append(tokens)
        past = out.online_kv
    if not torch.stack(checks).all():
        raise AssertionError("decoder accessed an unexpected page")
    return tuple(torch.cat(generated, dim=1)[0].tolist())


def _copy_reader(args, reader, tok, options, seed):
    if args.reader_mode == "prompt":
        return reader, [], _sha(dict(instruction=_COPY_INSTRUCTION, model=args.model_path))
    rng = random.Random(seed)
    torch.manual_seed(rng.getrandbits(63))
    copy = RopeAdapter(reader.backbone, "attuner_qlora", **options,
                       gradient_checkpointing=reader.backbone.device.type == "cuda").train()
    if copy.adapters.writer is not None:
        raise AssertionError("copy reader must be stateless")
    opt = torch.optim.AdamW(copy.adapters.parameters(), lr=5e-4)
    losses = []
    data_seed = rng.getrandbits(63)
    for step in range(args.copy_steps):
        pair = _pair(args, reader, tok, args.seq_len, "train", data_seed, step)
        host = _neutral_host(reader, tok, pair)
        opt.zero_grad(set_to_none=True)
        loss = 0.
        for w in _worlds(pair):
            for q, ans, page in ((w.question_ids, w.answer_ids, w.gold_page),
                                 (w.unrelated_question_ids, w.unrelated_answer_ids, w.unrelated_gold_page)):
                prompt = _ids(q + ans[:-1], reader.backbone.device)
                out = copy(host, prompt, logits_to_keep=4,
                           **_access(copy, host, page, (w.directive_page, w.init_page)))
                if not _check_pages(out, page, copy):
                    raise AssertionError("copy calibration did not receive its single gold page")
                ce = F.cross_entropy(out.logits[0].float(), _ids(ans, prompt.device)[0])
                (ce / 4).backward()
                loss += ce.item() / 4
        torch.nn.utils.clip_grad_norm_(copy.adapters.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        losses.append(loss)
        del host, out
    copy.eval().requires_grad_(False)
    return copy, losses, _weights_sha(copy.adapters)


@dataclass
class _Features:
    archive: torch.Tensor
    left: torch.Tensor
    right_page: torch.Tensor
    questions: tuple[torch.Tensor, torch.Tensor]
    directive: int
    gold: tuple[int, int]
    unrelated: int

    def writers(self, device):
        start = self.directive * self.right_page.size(1)
        left = self.left.to(device)
        both = torch.cat((left, left))
        both[1, start:start + self.right_page.size(1)] = self.right_page[0].to(device)
        return both


@torch.no_grad()
def _features(reader, tok, pair, *, cpu):
    c, r = _worlds(pair)
    if (c.question_ids != r.question_ids or c.unrelated_question_ids != r.unrelated_question_ids
            or c.unrelated_gold_page != r.unrelated_gold_page or c.gold_page == r.gold_page
            or c.directive_page != r.directive_page):
        raise AssertionError("invalid matched pair")
    # The frozen implementation checks every four-token slice, scans for leaked
    # codes, checks both neutral prefixes and compares non-directive hidden bytes.
    host, left, right = reader.prefill_evicted_pair(pair, tok)
    size = reader.page_size
    start = size * c.directive_page
    stop = size * _remote(reader, left.size(1))
    device = reader.backbone.device

    def store(t):
        # Copy slices on CPU too, so views don't pin the entire second history.
        return t.to("cpu", copy=True) if cpu else t

    # No decoder cache is supplied to the standalone question.
    questions = tuple(store(reader.prefill(_ids(q, device)).writer_hidden)
                      for q in (c.question_ids, c.unrelated_question_ids))
    return host, _Features(store(host.writer_hidden[:, :stop]), store(left),
                           store(right[:, start:start + size]), questions, c.directive_page,
                           (c.gold_page, r.gold_page), c.unrelated_gold_page)


def _cache(args, reader, tok, split, seed, count):
    data, manifest, seen = [], [], set()
    data_seed = random.Random(seed).getrandbits(63)
    for i in range(count):
        pair = _pair(args, reader, tok, args.seq_len, split, data_seed, i)
        c, r = _worlds(pair)
        identity = _sha([c.prefix_ids, r.prefix_ids])
        if identity in seen:
            raise AssertionError("duplicate cache pair")
        seen.add(identity)
        host, item = _features(reader, tok, pair, cpu=True)
        del host
        data.append(item)
        manifest.append(dict(index=i, prefix_sha256=identity, split=split,
                             gold_pages=(*item.gold, item.unrelated), directive=item.directive,
                             entity_ids=[bench._encode(tok, " " + name)
                                         for name in (c.entity, c.unrelated_entity)]))
    return data, _sha(manifest)


def _forward(router, item, size):
    device = router.log_scale.device
    addr = router.encode_archive_addresses(item.archive.to(device))
    states, alphas = router.build_state(item.writers(device))
    scores = [router.score_pages(q.to(device), states, addr, size, addr.size(1) // size,
                                 item.directive) for q in item.questions]
    return *scores, alphas


def _pair_ce(target, unrelated, item):
    ce_t = F.cross_entropy(target, target.new_tensor(item.gold, dtype=torch.long))
    ce_u = F.cross_entropy(unrelated, unrelated.new_full((2,), item.unrelated, dtype=torch.long))
    return ce_t, ce_u


def _objective(target, unrelated, alphas, item, arm, lambda_sparse):
    ce_t, ce_u = _pair_ce(target, unrelated, item)
    ce = .5 * (ce_t + ce_u)
    # Both cross-entropies average over worlds, as does this ONE penalty.
    loss = ce if arm == "c0_static" else ce + lambda_sparse * alphas.mean()
    return loss, ce.detach()


@torch.no_grad()
def _validate(router, val, size):
    router.eval()
    rows = []
    for item in val:
        t, u, _ = _forward(router, item, size)
        ce_t, ce_u = _pair_ce(t, u, item)
        paired = t.argmax(-1).eq(t.new_tensor(item.gold, dtype=torch.long)).all()
        uh = u.argmax(-1).eq(item.unrelated)
        rows.append(torch.stack((ce_t, ce_u, paired, uh[0], uh[1], paired & uh.all())))
    ce_t, ce_u, target, ctrl, rev, joint = torch.stack(rows).double().mean(0).tolist()
    return dict(val_ce=.5 * (ce_t + ce_u), val_target_ce=ce_t, val_unrelated_ce=ce_u,
                val_target_paired=target, val_unrelated_ctrl=ctrl, val_unrelated_rev=rev,
                val_unrelated=.5 * (ctrl + rev), val_joint4=joint)


def _train(args, router, cache, val, size, seed):
    opt = torch.optim.AdamW(router.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(args.steps, 1), eta_min=args.lr * .1)
    order = epoch_indices(len(cache), seed)
    usage = [0] * len(cache)
    draws = []
    recent = deque(maxlen=100)
    history, checkpoints = [], []
    best, best_weights = None, None
    for step in range(1 if args.steps else 0, args.steps + 1):
        if step:
            router.train()
            opt.zero_grad(set_to_none=True)
            step_ce = 0.
            # Optimizer updates are numbered from 1. Zero warmup gives full weight immediately.
            sparse_weight = args.lambda_sparse * min(1., step / max(1, args.sparse_warmup_steps))
            for _ in range(args.batch_size):
                i = next(order)
                draws.append((step, i))
                usage[i] += 1
                item = cache[i]
                loss, ce = _objective(*_forward(router, item, size), item, router.arm, sparse_weight)
                (loss / args.batch_size).backward()
                step_ce += ce.item() / args.batch_size
            torch.nn.utils.clip_grad_norm_(router.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            sched.step()
            recent.append(step_ce)
            history.append(dict(step=step, ce=step_ce, ma100_ce=statistics.fmean(recent),
                                lambda_sparse=0. if router.arm == "c0_static" else sparse_weight))
        if step % 250 == 0 or step == args.steps:
            result = dict(step=step, **_validate(router, val, size), sha256=_weights_sha(router))
            checkpoints.append(result)
            if best is None or (result["val_joint4"], -result["val_ce"]) > (
                    best["val_joint4"], -best["val_ce"]):
                best = result
                best_weights = {k: v.detach().cpu().clone() for k, v in router.state_dict().items()}
    distinct = sum(n > 0 for n in usage)
    if max(usage) - min(usage) > 1 or distinct != min(len(cache), args.steps * args.batch_size):
        raise AssertionError("cache epoch violated without-replacement sampling")
    return dict(cache_usage_min=min(usage), cache_usage_max=max(usage), cache_distinct_count=distinct,
                presentation_order_sha256=_sha(draws),
                cache_usage_distinct_count=distinct, ma100_ce=statistics.fmean(recent) if recent else None,
                train=history, validation=checkpoints, final=checkpoints[-1], best_val_joint4=best), best_weights


def _paired_metrics(nat, zero, swap, unrel, gold, ugold):
    """Zero and swap use paired exact success. Redirects use individual directions."""
    exchange = statistics.fmean(a == b for a, b in zip(swap, reversed(nat), strict=True))
    if exchange != 1.:
        raise AssertionError("swapped predictions did not exactly exchange")
    informative = nat[0] != nat[1]
    t = [p == g for p, g in zip(nat, gold, strict=True)]
    u = [p == g for p, g in zip(unrel, ugold, strict=True)]
    return dict(ctrl=float(t[0]), rev=float(t[1]), paired=float(all(t)),
                unrelated_ctrl=float(u[0]), unrelated_rev=float(u[1]),
                unrelated=statistics.fmean(u), joint4=float(all(t) and all(u)),
                zero=float(tuple(zero) == tuple(gold)), swap=float(tuple(swap) == tuple(gold)),
                pred_flips=float(informative), pred_exchange_rate=exchange,
                informative_pairs=int(informative),
                pred_exchange_rate_informative=exchange if informative else None,
                genuine_donor_redirect=statistics.fmean(
                    swap[i] != nat[i] and swap[i] == gold[1-i] for i in range(2)))


def _retention(original, fresh):
    """Conditional paired success. Zero original successes gives JSON null."""
    kept = sum(bool(a and b) for a, b in zip(original, fresh, strict=True))
    return kept / sum(original) if sum(original) else None


def _means(rows):
    return {k: statistics.fmean(row[k] for row in rows) for k in rows[0]}


def _summarize(rows):
    def aggregate(key):
        values = [row["metrics"][key] for row in rows]
        if key.endswith("_informative_pairs"):
            return sum(values)
        if key.endswith("_pred_exchange_rate_informative"):
            values = [v for v in values if v is not None]
            if not values:
                return None
        return statistics.fmean(values)

    result = {key: aggregate(key) for key in rows[0]["metrics"]}
    for endpoint in ("frozen_gen", "copy_gen"):
        original = [row["metrics"][endpoint + "_paired"] for row in rows]
        result[endpoint + "_retain_denominator"] = int(sum(original))
        for mode in ("fixed_page", "rerouted"):
            key = f"{endpoint}_{mode}_rebind"
            result[key + "_retain"] = _retention(
                original, [row["metrics"][key + "_paired"] for row in rows])
    cuts = {}
    for cut in rows[0]["m_U_cuts"]:
        margins = [m for row in rows for m in row["m_U_cuts"][cut]]
        hits = [p == row["unrelated_gold_page"] for row in rows for p in row["p_U_cuts"][cut]]
        cuts[cut] = dict(accuracy=statistics.fmean(hits), mean=statistics.fmean(margins),
                         median=statistics.median(margins),
                         q10=torch.tensor(margins, dtype=torch.float64).quantile(.1).item(),
                         negative_rate=statistics.fmean(x < 0 for x in margins))
    return dict(result, cuts=cuts, seq_len=rows[0]["seq_len"], n_pairs=len(rows),
                prefix_kv_immutable=True)


def _latch_metrics(lam, pair, manifest):
    """Average both worlds' rates. Token roles label only the binding clauses at evaluation."""
    if lam is None:
        return {}
    c = pair.control_doc
    # Equal-width interventions change vault identities at the same positions.
    clauses = [*range(*c.initial_span), *range(c.directive_start, c.directive_end)]

    def positions(role):
        ids = {manifest["token_ids"][name] for name in manifest[role]}
        return [i for i in clauses if c.prefix_ids[i] in ids]

    start = c.init_page * pair.page_size
    regions = dict(latch_project=positions("projects"), latch_vault=positions("vaults"),
                   latch_init_page=slice(start, start + pair.page_size),
                   latch_directive=slice(c.directive_start, c.directive_end),
                   latch_post_filler=slice(c.directive_end, None))
    means = torch.stack([lam[:, region].mean() for region in regions.values()])
    return dict(zip(regions, means.tolist(), strict=True))


def _route_pair(router, item, pair, fresh_host, manifest):
    """Measure cuts against one archive, then reroute with the very same M_F."""
    c = pair.control_doc
    size = pair.page_size
    n = item.archive.size(1) // size
    q, uq = item.questions
    positions = dict(M_I=c.initial_span[1], M_B=c.directive_start, M_D=c.directive_end,
                     M_F=item.left.size(1))
    cuts, lam = router.build_state_with_cuts(item.writers(q.device), positions, return_latch=True)
    addr = router.encode_archive_addresses(item.archive)
    new_addr = router.encode_archive_addresses(fresh_host.writer_hidden[:, :n * size])
    final = cuts["M_F"]

    def score(query, state, archive=addr, **kwargs):
        return router.score_pages(query, state, archive, size, n, item.directive, **kwargs)

    logits, norm = score(q, final, return_read_norm=True)
    nat = logits.argmax(-1).tolist()
    zero = score(q, final, zero_state=True).argmax(-1).tolist()
    swap = score(q, final.flip(0)).argmax(-1).tolist()
    rerouted = score(q, final, new_addr).argmax(-1).tolist()
    margins, pages = {}, {}
    for name, state in cuts.items():
        u = score(uq, state)
        pages[name] = u.argmax(-1).tolist()
        others = u.clone()
        others[:, item.unrelated] = -torch.inf
        margins[name] = (u[:, item.unrelated] - others.amax(-1)).tolist()
    metrics = _paired_metrics(nat, zero, swap, pages["M_F"], item.gold, [item.unrelated] * 2)
    return dict(p_nat=nat, p_zero=zero, p_swap=swap, p_unrel=pages["M_F"],
                p_fresh_rerouted=rerouted, cut_positions=positions, m_U_cuts=margins,
                p_U_cuts=pages, read_norm=norm.tolist(),
                metrics=dict(mean_read_norm=norm.mean().item(), **_latch_metrics(lam, pair, manifest),
                             **{"route_" + k: v for k, v in metrics.items()}))


def _generate_pair(row, pair, fresh, tok, decode, endpoint, prompt):
    worlds = _worlds(pair)
    c = worlds[0]
    q = _question(tok, c, prompt=prompt)
    uq = _question(tok, c, unrelated=True, prompt=prompt)
    gold = [w.answer_ids for w in worlds]
    new_gold = [w.answer_ids for w in _worlds(fresh)]
    # Cache only identical decoder requests, never states, gold labels or scores.
    def generate(pages, question=q, intervention="natural"):
        return [decode(endpoint, intervention, question, p) for p in pages]

    data = dict(gen_nat=generate(row["p_nat"]), gen_zero=generate(row["p_zero"]),
                gen_swap=generate(row["p_swap"], intervention="swap"), gen_unrel=generate(row["p_unrel"], uq),
                gen_fresh_fixed=generate(row["p_nat"], intervention="fresh"),
                gen_fresh_rerouted=generate(row["p_fresh_rerouted"], intervention="fresh"))
    metrics = _paired_metrics(data["gen_nat"], data["gen_zero"], data["gen_swap"],
                              data["gen_unrel"], gold, [w.unrelated_answer_ids for w in worlds])
    metrics["fixed_page_rebind_paired"] = float(data["gen_fresh_fixed"] == new_gold)
    metrics["rerouted_rebind_paired"] = float(data["gen_fresh_rerouted"] == new_gold)
    row["metrics"].update({f"{endpoint}_gen_{k}": v for k, v in metrics.items()})
    row.setdefault("gen_token_ids", {})[endpoint] = data
    for k, values in data.items():
        row.setdefault(k, {})[endpoint] = [tok.decode(v) for v in values]


@torch.no_grad()
def _evaluate(args, reader, copy, tok, routers, seeds, length, count, examples):
    namespace = "eval_16k" if length == 16384 else "eval_4k"
    manifest = (build_legacy_manifests(tok) if args.protocol == "legacy" else build_manifests(tok))[args.split]
    seed = random.Random(seeds[namespace]).getrandbits(63)
    rebind = random.Random(namespace_seed(seeds["rebind"], length))
    panels = {key: [] for key in routers}
    elapsed = Counter()
    for i in range(count):
        pair = _pair(args, reader, tok, length, args.split, seed, i)
        fresh_seed = rebind.getrandbits(63)
        fresh = bench.rebind_archive_payloads(pair, tok, fresh_seed)
        c, r = _worlds(pair)
        host, item = _features(reader, tok, pair, cpu=False)
        new_host = _neutral_host(reader, tok, fresh)

        @lru_cache(maxsize=None)
        def decode(endpoint, intervention, question, page):
            # Keep swap decodes independent of natural predictions, so exact
            # exchange checks the reader as well as the router.
            return _decode(reader if endpoint == "frozen" else copy, new_host if intervention == "fresh" else host,
                           question, page, (c.directive_page,))

        with _audit(host) as original_sha, _audit(new_host) as rebound_sha:
            if original_sha == rebound_sha:
                raise AssertionError("fresh payloads did not change the decoder cache")
            for key, router in routers.items():
                start = _clock(reader.backbone.device)
                arm, checkpoint = key
                row = dict(kind="pair", protocol=args.protocol, arm=arm, checkpoint=checkpoint,
                           index=i, seq_len=length,
                           split=pair.split, seed=seed, rebind_seed=fresh_seed,
                           entities=(c.entity, c.unrelated_entity), gold_pages=item.gold,
                           unrelated_gold_page=item.unrelated, excluded_pages=[c.directive_page],
                           answers=(c.answer, r.answer), answer_ids=(c.answer_ids, r.answer_ids),
                           unrelated_answer=c.unrelated_answer, unrelated_answer_ids=c.unrelated_answer_ids,
                           fresh_answers=[w.answer for w in _worlds(fresh)],
                           fresh_answer_ids=[w.answer_ids for w in _worlds(fresh)],
                           prefix_sha256=original_sha, fresh_prefix_sha256=rebound_sha,
                           **_route_pair(router, item, pair, new_host, manifest))
                for endpoint in ("frozen", "copy"):
                    _generate_pair(row, pair, fresh, tok, decode, endpoint,
                                   endpoint == "copy" and args.reader_mode == "prompt")
                if arm == "c0_static" and any(row["metrics"][p + "_genuine_donor_redirect"]
                                              for p in ("route", "frozen_gen", "copy_gen")):
                    raise AssertionError("static control produced a donor redirect")
                panels[key].append(row)
                examples.append(row)
                elapsed[key] += _clock(reader.backbone.device) - start
        decode.cache_clear()
        del host, new_host, item
    return {key: dict(_summarize(rows), protocol=args.protocol, eval_sec=elapsed[key])
            for key, rows in panels.items()}


def _error_category(text, stale, archive):
    if text == "1234":
        return "1234"
    if text == stale:
        return "stale_code"
    if text in archive:
        return "other_archive_code"
    if not re.fullmatch("[0-9]{4}", text):
        return "non_4_digit"
    return "other"


@torch.no_grad()
def _oracle(args, reader, tok, length, count, examples):
    bins = ("1234", "stale_code", "other_archive_code", "non_4_digit", "other")
    hist = {mode: Counter(dict.fromkeys(bins, 0)) for mode in ("original", "neutral")}
    scores = {mode: [] for mode in hist}
    for i in range(count):
        pair = _pair(args, reader, tok, length, "dev", 81, i)
        c, r = _worlds(pair)
        archive = set(bench._CODE.findall(c.archive))
        host = _neutral_host(reader, tok, pair)
        with _audit(host) as digest:
            for mode in hist:
                hits, outputs = [], []
                for w, unrelated in ((c, False), (r, False), (c, True), (r, True)):
                    q = _question(tok, w, unrelated, prompt=mode == "neutral")
                    page = w.unrelated_gold_page if unrelated else w.gold_page
                    gold = w.unrelated_answer_ids if unrelated else w.answer_ids
                    gen = _decode(reader, host, q, page, (w.directive_page, w.init_page))
                    hits.append(gen == gold)
                    error = None
                    if gen != gold:
                        error = _error_category(tok.decode(gen), None if unrelated else w.stale, archive)
                        hist[mode][error] += 1
                    outputs.append(dict(page=page, gold=gold, generated=gen, text=tok.decode(gen),
                                        error=error))
                scores[mode].append(dict(ctrl=hits[0], rev=hits[1], paired=all(hits[:2]),
                                         unrelated=statistics.fmean(hits[2:])))
                examples.append(dict(kind="oracle", mode=mode, index=i, seed=81, split="dev",
                                     seq_len=length, prefix_sha256=digest, outputs=outputs))
        del host
    return dict(seed=81, split="dev", seq_len=length, n_pairs=count, prefix_kv_immutable=True,
                instruction=_COPY_INSTRUCTION,
                **{m: dict(_means(scores[m]), error_histogram=hist[m]) for m in hist})


@torch.no_grad()
def _prefill_crossed(reader, tok, quartet):
    """Use page-granular common-future isolation as in prefill_evicted_pair.

    "crossed_isolation_granularity": "page_granular_outside_excluded_directive_pages"
    Writer hidden states are bitwise identical outside the two excluded pages.
    Filler after a directive on its own page may still depend on that directive.
    Each page sees neutral prose at the other update, so only the router carries
    information across updates. The single decoder host keeps real codes.
    """
    size = quartet.page_size
    pages = quartet.directive_pages
    device = reader.backbone.device
    base = quartet.worlds[0]
    positions = quartet.payload_positions
    forbidden = {base.prefix_ids[p:p + 4] for p in positions}
    if (len(forbidden) != 9 or len(positions) != 9 or quartet.mask_ids in forbidden
            or quartet.mask_ids != bench._encode(tok, bench._MASK) or size != reader.page_size
            or len(set(pages)) != 2 or max(positions) + 4 > min(pages) * size):
        raise AssertionError("invalid crossed archive or page geometry")
    _, filler = bench._fill(tok, size, random.Random("v5.2/neutral"))
    spans = [slice(p * size, (p + 1) * size) for p in pages]

    def neutral(world):
        ids = list(world.prefix_ids)
        for span in spans:
            if world.prefix_ids[span] == filler:
                raise AssertionError("expected a real directive")
            ids[span] = filler
        return tuple(ids)

    common = neutral(base)
    if any(neutral(w) != common or w.question_ids != base.question_ids for w in quartet.worlds):
        raise AssertionError("crossed worlds do not share a common neutral host")
    host = reader.prefill(_ids(common, device))
    masked = list(common)
    for p in positions:
        masked[p:p + 4] = quartet.mask_ids

    def safe_ids(ids):
        if not forbidden.isdisjoint(zip(ids, ids[1:], ids[2:], ids[3:])):
            raise AssertionError("an archive payload entered the crossed writer")
        return _ids(ids, device)

    shared = reader.prefill(safe_ids(masked)).writer_hidden
    writers = shared.expand(4, -1, -1).clone()
    outside = torch.ones(len(masked), dtype=torch.bool, device=device)
    for entity, span in enumerate(spans):
        outside[span] = False
        variants = [quartet.worlds[i].prefix_ids[span] for i in (0, 1 << entity)]
        hidden = reader.prefill_pair(safe_ids(masked[:span.start]), [safe_ids(v) for v in variants])
        slices = [h.writer_hidden[0, span] for h in hidden]
        if torch.equal(*slices):
            raise AssertionError("crossed writer failed to distinguish an update")
        for i, world in enumerate(quartet.worlds):
            bit = (i >> entity) & 1
            if world.prefix_ids[span] != variants[bit]:
                raise AssertionError("crossed update depends on the other intervention")
            writers[i, span] = slices[bit]
        del hidden, slices
    if not torch.equal(writers[:, outside].view(torch.uint8),
                       shared[:, outside].expand(4, -1, -1).view(torch.uint8)):
        raise AssertionError("crossed writer differs outside the directive pages")
    return host, writers


def _crossed_metrics(hits):
    """For Pi, average its paired exact score over the other project's two settings."""
    return dict(
        crossed_p0_paired=statistics.fmean(hits[i][0] and hits[i+1][0] for i in (0, 2)),
        crossed_p1_paired=statistics.fmean(hits[i][1] and hits[i+2][1] for i in (0, 1)),
        crossed_both_targets_quartet=float(all(a and b for a, b, _ in hits)),
        crossed_p2_unchanged=statistics.fmean(row[2] for row in hits),
        crossed_p2_quartet=float(all(row[2] for row in hits)),
        crossed_all3_quartet=float(all(all(row) for row in hits)),
    )


@torch.no_grad()
def _crossed(args, reader, copy, tok, routers, seed, length, count, examples):
    seed = random.Random(seed).getrandbits(63)
    stats = {key: [] for key in routers}
    elapsed = Counter()
    size = reader.page_size
    n = _remote(reader, length)
    for i in range(count):
        quartet = make_crossed_quartet(tok, length, args.split, seed, i,
                                       page_size=size, local_window=reader.local_window)
        host, writers = _prefill_crossed(reader, tok, quartet)
        base = quartet.worlds[0]
        gold = [w.gold_pages for w in quartet.worlds]
        answers = [[bench._encode(tok, a) for a in w.answers] for w in quartet.worlds]
        excluded = quartet.directive_pages
        questions = [reader.prefill(_ids(q, writers.device)).writer_hidden for q in base.question_ids]

        @lru_cache(maxsize=None)
        def decode(endpoint, j, page):
            ids = base.question_ids[j]
            if endpoint == "copy" and args.reader_mode == "prompt":
                ids = _with_instruction(tok, base.entities[j], tok.decode(ids))
            return _decode(reader if endpoint == "frozen" else copy, host, ids, page, excluded)

        with _audit(host) as digest:
            for key, router in routers.items():
                start = _clock(reader.backbone.device)
                arm, checkpoint = key
                states, _ = router.build_state(writers)
                addr = router.encode_archive_addresses(host.writer_hidden[:, :n * size])
                logits = [router.score_pages(q, states, addr, size, n, excluded) for q in questions]
                pages = torch.stack(logits, 1).argmax(-1).tolist()
                metrics = _crossed_metrics([[p == g for p, g in zip(pred, want, strict=True)]
                                            for pred, want in zip(pages, gold, strict=True)])
                if arm == "query_blind" and (metrics["crossed_both_targets_quartet"]
                                             or any(len(set(row)) != 1 for row in pages)):
                    raise AssertionError("constant-query control used entity information")
                generations = {}
                for endpoint in ("frozen", "copy"):
                    gen = [[decode(endpoint, j, p) for j, p in enumerate(pred)] for pred in pages]
                    generations[endpoint] = gen
                    hits = [[p == g for p, g in zip(pred, want, strict=True)]
                            for pred, want in zip(gen, answers, strict=True)]
                    metrics.update({f"{endpoint}_gen_{k}": v for k, v in _crossed_metrics(hits).items()})
                stats[key].append(metrics)
                examples.append(dict(kind="crossed", arm=arm, checkpoint=checkpoint, index=i,
                                     seed=seed, split=args.split, seq_len=length, entities=base.entities,
                                     excluded_pages=excluded, prefix_sha256=digest, gold_pages=gold,
                                     answer_ids=answers, p_nat=pages, gen_token_ids=generations, metrics=metrics))
                elapsed[key] += _clock(reader.backbone.device) - start
        decode.cache_clear()
        del host, writers
    return {key: dict(_means(rows), n_quartets=len(rows), seq_len=length,
                      eval_sec=elapsed[key], prefix_kv_immutable=True)
            for key, rows in stats.items()}


def _arguments(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", default="tiny", help="tiny or a local Qwen2.5 model directory")
    ap.add_argument("--device", help="CPU for tiny, CUDA for local Qwen by default")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=81)
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--protocol", choices=("exchangeable", "legacy"), default="exchangeable")
    ap.add_argument("--arms", help="comma-separated subset of " + ", ".join(ROUTER_ARMS))
    ap.add_argument("--seq-len", type=int)
    ap.add_argument("--n-cache", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch-size", type=int, help="pairs per optimizer step")
    ap.add_argument("--lr", type=float, default=.002)
    ap.add_argument("--lambda-sparse", type=float, default=.01)
    ap.add_argument("--sparse-warmup-steps", type=int, default=250,
                    help="optimizer steps to reach the full sparsity penalty (0 disables warmup)")
    ap.add_argument("--copy-steps", type=int)
    ap.add_argument("--reader-mode", choices=("copy", "prompt"), default="copy")
    ap.add_argument("--val-pairs", type=int)
    ap.add_argument("--eval-pairs", type=int)
    ap.add_argument("--eval-legacy", action="store_true",
                    help="also score the same checkpoints on the 4K Stage 0A panel")
    ap.add_argument("--eval-16k-pairs", type=int, default=0)
    ap.add_argument("--crossed-eval", action="store_true")
    ap.add_argument("--crossed-pairs", type=int)
    ap.add_argument("--crossed-16k-pairs", type=int,
                    help="16K quartets (default min of --crossed-pairs and --eval-16k-pairs)")
    ap.add_argument("--check-prompt-oracle", action="store_true",
                    help="run only this diagnostic unless --arms, --crossed-eval or --eval-legacy is supplied")
    ap.add_argument("--oracle-pairs", type=int)
    ap.add_argument("--d-state", type=int, default=64)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--n-slots", type=int, default=8)
    ap.add_argument("--init-bias", type=float, default=-3.0)
    ap.add_argument("--key-latch", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gdn-decay-bias", type=float, default=9.5)
    ap.add_argument("--normalize-read", action="store_true")
    ap.add_argument("--tie-addr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--score-mode", choices=("lse", "amax"), default="lse")
    args = ap.parse_args(argv)
    tiny = args.model_path == "tiny"
    defaults = dict(device=("cpu", "cuda"), seq_len=(512, 4096), steps=(1, 2000), n_cache=(2, 800),
                    batch_size=(1, 2), copy_steps=(1, 60), eval_pairs=(1, 64), val_pairs=(1, 16))
    for k, values in defaults.items():
        if getattr(args, k) is None:
            setattr(args, k, values[0 if tiny else 1])
    if args.oracle_pairs is None:
        args.oracle_pairs = args.eval_pairs
    if args.crossed_pairs is None:
        args.crossed_pairs = args.eval_pairs
    if args.crossed_16k_pairs is None:
        args.crossed_16k_pairs = min(args.crossed_pairs, args.eval_16k_pairs)
    elif args.crossed_16k_pairs <= 0:
        ap.error("--crossed-16k-pairs must be positive")
    if min(args.steps, args.copy_steps, args.eval_16k_pairs, args.lambda_sparse,
           args.sparse_warmup_steps) < 0 or min(
            args.seq_len, args.n_cache, args.batch_size, args.lr, args.eval_pairs, args.val_pairs,
            args.crossed_pairs, args.oracle_pairs) <= 0:
        ap.error("invalid count, learning rate or sparsity penalty")
    if args.seq_len == 16384 and args.eval_16k_pairs:
        ap.error("--eval-16k-pairs is a transfer panel for shorter training lengths")
    if args.arms is None:
        oracle_only = args.check_prompt_oracle and not (args.crossed_eval or args.eval_legacy)
        args.arms = [] if oracle_only else list(ROUTER_ARMS)
    else:
        args.arms = [name.strip() for name in args.arms.split(",")]
        if len(args.arms) != len(set(args.arms)) or set(args.arms) - set(ROUTER_ARMS):
            ap.error("expected a comma-separated list of unique router arms")
    if args.crossed_eval and "query_blind" not in args.arms:
        args.arms.append("query_blind")
    return args


def _fit_arms(args, reader, tok, report, seeds):
    """Train all arms before opening reporting panels. Retain at most two states per arm."""
    size = reader.page_size
    cache, report["cache_sha256"] = _cache(args, reader, tok, "train", seeds["cache"], args.n_cache)
    val, report["validation_sha256"] = _cache(args, reader, tok, "dev", seeds["validation"], args.val_pairs)
    hp = {k: getattr(args, k) for k in ("d_state", "chunk_size", "n_slots", "init_bias", "key_latch",
                                        "gdn_decay_bias", "normalize_read", "tie_addr", "score_mode")}
    hidden = reader.backbone.config.hidden_size
    torch.manual_seed(seeds["master_init"])
    master = NoPEPageRouter(hidden, **hp)
    report["shared_init_sha256"] = shared_init_sha256(master)
    routers = {}
    for arm in args.arms:
        torch.manual_seed(namespace_seed(seeds["master_init"], arm))
        router = NoPEPageRouter(hidden, arm=arm, **hp)
        copy_shared_init(master, router)
        sha = shared_init_sha256(router)
        if sha != report["shared_init_sha256"]:
            raise AssertionError("router shared initialization drifted")
        router.to(reader.backbone.device)
        start = _clock(reader.backbone.device)
        record, best = _train(args, router, cache, val, size, seeds["train_order"])
        record.update(train_sec=_clock(reader.backbone.device) - start,
                      shared_init_sha256=sha, param_count=param_count_breakdown(router))
        order_sha = record["presentation_order_sha256"]
        if report.setdefault("presentation_order_sha256", order_sha) != order_sha:
            raise AssertionError("training presentation order differed between arms")
        report["arms"][arm] = record
        routers[arm, "final"] = router.eval()
        if record["best_val_joint4"]["step"] != args.steps:
            best_router = NoPEPageRouter(hidden, arm=arm, **hp)
            best_router.load_state_dict(best)
            routers[arm, "best"] = best_router.to(reader.backbone.device).eval()
    return routers


def _eval_panels(args, reader, copy, tok, routers, seeds, report, examples):
    """Keep all final and best checkpoints fixed across reporting panels."""
    records = report["arms"]
    report["arm_timing_scope"] = (
        "Training includes validation. Evaluation sums routing and generation for all retained "
        "checkpoints, charging cached decodes to the first requester. Shared setup, prefill and "
        "KV audits are included only in wall_sec. eval_crossed_sec covers both lengths."
    )
    for arm, record in records.items():
        record.update(eval_4k_sec=0., eval_16k_sec=0., eval_crossed_sec=0., eval_legacy_sec=0.,
                      best_eval_checkpoint="best" if (arm, "best") in routers else "final")

    def store(name, timer, panel):
        for (arm, checkpoint), metrics in panel.items():
            record = records[arm]
            expected = record["final" if checkpoint == "final" else "best_val_joint4"]["sha256"]
            if _weights_sha(routers[arm, checkpoint]) != expected:
                raise AssertionError(f"{arm} {checkpoint} weights changed during {name}")
            metrics["checkpoint_sha256"] = expected
            record[name if checkpoint == "final" else "best_" + name] = metrics
            record[timer] += metrics["eval_sec"]

    store("eval", "eval_16k_sec" if args.seq_len == 16384 else "eval_4k_sec",
          _evaluate(args, reader, copy, tok, routers, seeds, args.seq_len, args.eval_pairs, examples))
    if args.eval_16k_pairs:
        store("eval_16k", "eval_16k_sec",
              _evaluate(args, reader, copy, tok, routers, seeds, 16384, args.eval_16k_pairs, examples))
    if args.eval_legacy:
        # Change only the evaluation generator, leaving training and calibration untouched.
        if args.protocol == "legacy" and args.seq_len == 4096:
            for record in records.values():
                record["eval_4k_legacy"] = record["eval"]
                if "best_eval" in record:
                    record["best_eval_4k_legacy"] = record["best_eval"]
        else:
            legacy = argparse.Namespace(**{**vars(args), "protocol": "legacy"})
            store("eval_4k_legacy", "eval_legacy_sec",
                  _evaluate(legacy, reader, copy, tok, routers, seeds, 4096, args.eval_pairs, examples))
    if args.crossed_eval:
        store("crossed", "eval_crossed_sec",
              _crossed(args, reader, copy, tok, routers, seeds["crossed"],
                       args.seq_len, args.crossed_pairs, examples))
        if args.eval_16k_pairs:
            store("eval_16k_crossed", "eval_crossed_sec",
                  _crossed(args, reader, copy, tok, routers, seeds["crossed_16k"],
                           16384, args.crossed_16k_pairs, examples))
    for record in records.values():
        record["total_arm_sec"] = sum(record[k] for k in (
            "train_sec", "eval_4k_sec", "eval_16k_sec", "eval_crossed_sec", "eval_legacy_sec"))


def _run(args, examples):
    seeds = {ns: namespace_seed(args.seed, ns) for ns in _NAMESPACES}
    torch.manual_seed(seeds["backbone"])
    tiny = args.model_path == "tiny"
    model, tok, opts = _load(args.model_path, args.device, torch.float32 if tiny else torch.bfloat16)
    if tiny:
        tok = TinyTokenizer()
        model.resize_token_embeddings(tok.vocab_size, mean_resizing=False)
        model.requires_grad_(False).eval()
    opts["top_k"] = 1
    reader = RopeAdapter(model, "oracle_evidence", **opts).eval()
    manifests = build_legacy_manifests(tok) if args.protocol == "legacy" else build_manifests(tok)
    report = dict(settings={k: v for k, v in vars(args).items() if k != "out_json"},
                  reader_settings=opts, namespace_seeds=seeds, torch_version=torch.__version__,
                  crossed_isolation_granularity="page_granular_outside_excluded_directive_pages",
                  manifests=manifests, arms={})
    if args.protocol == "legacy" and args.crossed_eval:
        report["crossed_manifests"] = build_manifests(tok)
    if args.eval_legacy and args.protocol != "legacy":
        report["legacy_manifests"] = build_legacy_manifests(tok)
    if args.check_prompt_oracle:
        report["prompt_oracle"] = _oracle(args, reader, tok, args.seq_len, args.oracle_pairs, examples)
        if args.eval_16k_pairs:
            report["prompt_oracle_16k"] = _oracle(args, reader, tok, 16384, args.eval_16k_pairs, examples)
    if args.arms:
        copy, losses, sha = _copy_reader(args, reader, tok, opts, seeds["copy_reader"])
        report.update(copy_reader_sha256=sha, copy_reader_losses=losses)
        routers = _fit_arms(args, reader, tok, report, seeds)
        _eval_panels(args, reader, copy, tok, routers, seeds, report, examples)
        if args.reader_mode == "copy" and _weights_sha(copy.adapters) != sha:
            raise AssertionError("copy reader changed across arms")
    # Reached only after every host's before/after SHA-256 audit succeeded.
    report["prefix_kv_immutable"] = True
    return report


def main(argv=None):
    args = _arguments(argv)
    start = time.perf_counter()
    threads = torch.get_num_threads()
    examples = []
    try:
        if args.device == "cpu" and args.model_path == "tiny":
            torch.set_num_threads(1)
        report = _run(args, examples)
    finally:
        torch.set_num_threads(threads)
    path = args.out_json
    sibling = path.with_name(path.stem + "_examples.jsonl")
    lines = "".join(json.dumps(row, allow_nan=False) + "\n" for row in examples)
    report.update(examples=sibling.name, examples_sha256=hashlib.sha256(lines.encode()).hexdigest(),
                  example_count=len(examples), wall_sec=time.perf_counter() - start)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    sibling.write_text(lines, encoding="utf-8")
    path.write_text(payload, encoding="utf-8")
    return report


if __name__ == "__main__":
    main()

