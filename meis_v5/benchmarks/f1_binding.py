"""Counterbalanced scoped pointer chains and the isolated indexing experiment."""

from __future__ import annotations

import random
from dataclasses import replace

from ..config import ModelConfig
from ..contracts import BatchSample, MemoryContext, StructuredRecord
from . import draw_codes, family, family_indices, family_number, make_sample

# A query selects a scope and a focal relation. Subsequent lookups use shared
# link addresses. All addresses are public and independent of the code alphabet.
_SHARED, _LINK, _VALUE = 24, 20, 21


def make_f1_sample(
    seed: int = 0, *, split: str = "train", family_index: int | None = None,
    depth: int | None = None, layout: str = "std", seq_len: int | None = None,
    chunk_size: int = 64,
) -> BatchSample:
    """Follow one scoped binding and depth-1 further links to a terminal code."""
    index = family_number(split, seed, family_index)
    family_id, rng = family("f1", split, seed, family_index)
    base = seed if family_index is not None else 0
    block = f"f1:{split}:{base}:{index // 128}"
    # Each block crosses all seven binary factors. Adjacent parents reverse
    # the same unordered ID edge, defeating any fixed ID priority ordering.
    cell = (index % 128) ^ random.Random(block).randrange(128)
    swap = cell & 1
    bit = (cell >> 1) & 1
    focal = (cell >> 2) & 1
    display = (cell >> 3) & 1
    recent = (cell >> 4) & 1
    if depth is None:
        depth = 1 + (((cell >> 5) ^ bit) & 1)
    if depth not in (1, 2, 3, 4) or (depth > 2 and split != "eval"):
        raise ValueError("Depths 1-2 are standard. Depths 3-4 require the eval split.")
    if layout not in ("std", "reord"):
        raise ValueError(f"Unknown F1 layout: {layout}")
    scope = 16 + (((cell >> 6) ^ focal ^ recent) & 1)
    pair_rng = random.Random(f"{block}:ids:{index // 2}")
    pair = sorted(pair_rng.sample(range(32, 96), 2))
    active, alternate = pair[swap], pair[1 - swap]

    # Four root records cover both roles in both scopes. The other scope
    # reverses the switch. At every later hop, BOTH possible paths continue.
    addresses = iter(rng.sample(range(128, 240), 32))
    source = next(addresses)
    links = sorted((next(addresses), next(addresses)))
    edges = [
        (16 + s, source, 18 + role, links[role ^ bit ^ (16 + s != scope)])
        for s in range(2) for role in range(2)
    ]
    path = [links[focal ^ bit]]
    for _ in range(depth - 1):
        destinations = [next(addresses), next(addresses)]
        edges.extend((_SHARED, src, _LINK, dst) for src, dst in zip(links, destinations))
        path.append(destinations[links.index(path[-1])])
        links = sorted(destinations)

    # Fill the remaining address space with unrelated bindings and terminals.
    keys = [path[-1], links[1 - links.index(path[-1])]]
    n_terminals = 16
    keys.extend(next(addresses) for _ in range(n_terminals - 2))
    while len(edges) < 8:
        edges.append((_SHARED, next(addresses), _LINK, rng.choice(keys[2:])))
    entities = [active, alternate] + rng.sample(
        [i for i in range(32, 96) if i not in pair], n_terminals - 2
    )
    count = n_terminals + len(edges)
    epochs = [recent, 1 - recent] + [rng.randrange(2) for _ in range(count - 2)]
    codes = draw_codes(rng, count)
    # Balance the winning code's lexical rank independently of its ID rank.
    codes[:2] = sorted(codes[:2], reverse=bool(swap ^ pair_rng.randrange(2)))
    records = []
    for i, (key, entity) in enumerate(zip(keys, entities)):
        records.append(StructuredRecord(
            record_id=f"r{entity}", role="terminal", canonical_role="value",
            scope_id=str(_SHARED), entity_id=str(entity), relation="value", epoch=epochs[i],
            physical_pos=i, binding_key=str(key), support_node=f"r{entity}",
            header_token_ids=(_SHARED, entity, _VALUE, 22 + epochs[i], key),
            payload_token_ids=codes[i], is_terminal_record=True,
        ))
    for i, (s, src, rel, dst) in enumerate(edges, start=n_terminals):
        rid = f"b{s}_{src}_{rel}"
        records.append(StructuredRecord(
            record_id=rid, role="binding", canonical_role="binding",
            scope_id=str(s), entity_id=str(src), relation=str(rel), epoch=epochs[i],
            physical_pos=i, binding_key=str(dst), support_node=rid,
            header_token_ids=(s, src, rel, 22 + epochs[i], dst),
            payload_token_ids=codes[i], is_binding_header=True,
        ))

    # Parents eight apart flip display order on the same pair of slots.
    # Deal each physical position once per matching, including binding slots.
    pair_number = 8 * (index // 16) + index % 8
    matching, pair_index = divmod(pair_number, count // 2)
    slots = random.Random(f"f1:{split}:{base}:slots:{matching}").sample(range(count), count)
    offset = 2 * pair_index
    positions = sorted(slots[offset:offset + 2], reverse=bool(display))
    others = [p for p in range(count) if p not in positions]
    rng.shuffle(others)
    order = positions + others
    if layout == "reord":
        order = [count - 1 - p for p in order]
    display_records = tuple(sorted(
        (replace(r, physical_pos=p) for r, p in zip(records, order)),
        key=lambda r: r.physical_pos,
    ))
    query = (scope, source, 18 + focal)
    binding = next(r for r in records if r.header_token_ids[:3] == query)
    target = records[0]
    memory = MemoryContext(
        records=display_records, eligible_mask=(True,) * count,
        valid_binding_ids=(binding.record_id,), valid_terminal_ids=(target.record_id,),
        valid_paths=((binding.record_id, target.record_id),),
        # At depth four, the two other-scope roots would displace live links
        # from the eight-header lookup. The query scope is public.
        pass1_candidate_indices=tuple(
            r.physical_pos for r in display_records
            if r.is_binding_header and (len(edges) <= 8 or int(r.scope_id) in (scope, _SHARED))
        ),
    )
    return make_sample(
        "f1_binding", family_id, memory, query, target.payload_token_ids,
        seq_len=seq_len, chunk_size=chunk_size,
        meta={"depth": depth, "layout": layout, "scope_id": scope, "binding_bit": bit,
              "active_id": active, "alternate_id": alternate, "role_swap": swap,
              "focal_role": focal, "display_order": int(order[0] > order[1]),
              "active_more_recent": recent},
    )


def simultaneous_access_ceiling(n: int = 16, a: int = 16, k: int = 1) -> float:
    """Success bound for k addresses committed before the resolver lookup."""
    if n < 1 or a < 1 or not 0 <= k <= n:
        raise ValueError("Require n, a >= 1 and 0 <= k <= n")
    return k / n + (1 - k / n) / a


def make_f1_isolated_access_sample(
    seed: int = 0, *, split: str = "eval", family_index: int | None = None,
    seq_len: int | None = None, chunk_size: int = 64,
) -> BatchSample:
    """Only a resolver read reveals J. Terminal headers and query are constant."""
    family_id, rng = family("f1", split, seed, family_index)
    j = rng.randrange(16)
    resolver = StructuredRecord(
        record_id="resolver", role="binding", canonical_role="binding", scope_id="0",
        entity_id="index", relation="resolve", epoch=0, physical_pos=0,
        binding_key=str(j), support_node="resolver", header_token_ids=(32, 16 + j),
        payload_token_ids=(), is_binding_header=True,
    )
    bindings = [resolver]
    for i in range(1, 8):
        key = rng.randrange(16)
        bindings.append(replace(
            resolver, record_id=f"b{i}", support_node=f"b{i}", entity_id=f"index{i}",
            binding_key=str(key), header_token_ids=(32 + i, 16 + key),
        ))
    rng.shuffle(bindings)
    bindings = tuple(replace(r, physical_pos=i) for i, r in enumerate(bindings))
    terminals = tuple(
        StructuredRecord(
            record_id=f"r{i}", role="terminal", canonical_role="value", scope_id="0",
            entity_id=str(i), relation="value", epoch=0, physical_pos=i + len(bindings),
            binding_key=str(i), support_node=f"r{i}", header_token_ids=(16 + i,),
            payload_token_ids=(256 + rng.randrange(16),), is_terminal_record=True,
        )
        for i in range(16)
    )
    target = terminals[j]
    memory = MemoryContext(
        records=bindings + terminals, eligible_mask=(True,) * (len(bindings) + len(terminals)),
        pass1_candidate_indices=tuple(range(len(bindings))), valid_binding_ids=("resolver",),
        valid_terminal_ids=(target.record_id,), valid_paths=(("resolver", target.record_id),),
        isolate_query_segment=True,
    )
    return make_sample(
        "f1_binding", family_id, memory, (32,), target.payload_token_ids,
        seq_len=seq_len, chunk_size=chunk_size, meta={"layout": "isolated_access", "depth": 1},
    )


def generate_f1_eval_set(
    split: str, n_families: int, cfg: ModelConfig, seed: int,
) -> list[BatchSample]:
    """Paired standard/reordered worlds and a held-out deeper composition."""
    samples = []
    for i in family_indices(split, n_families):
        args = dict(split=split, family_index=i, chunk_size=cfg.chunk_size)
        standard = make_f1_sample(seed, **args)
        samples.extend((standard, make_f1_sample(seed, layout="reord", **args)))
        if split == "eval":
            samples.append(make_f1_sample(seed, depth=standard.meta["depth"] + 2, **args))
    return samples


def make_f1_isolated_access_set(
    split: str, n_families: int, cfg: ModelConfig, seed: int,
) -> list[BatchSample]:
    return [
        make_f1_isolated_access_sample(seed, split=split, family_index=i, chunk_size=cfg.chunk_size)
        for i in family_indices(split, n_families)
    ]
