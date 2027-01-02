"""Shared family sampling and causal serialization for Regime S benchmarks."""

from __future__ import annotations

import random
from dataclasses import replace

import torch

from ..config import ANS_ID, BOS_ID, PAD_ID, QUERY_SEP_ID, REC_HDR_ID, REC_VAL_ID
from ..contracts import BatchSample, MemoryContext

_SPLITS = {"train": ("tr", None), "dev": ("dv", 128), "eval": ("ev", 512)}


def family_indices(split: str, n_families: int) -> range:
    if split not in _SPLITS:
        raise ValueError(f"Unknown family split: {split}")
    limit = _SPLITS[split][1]
    if n_families < 0 or (limit is not None and n_families > limit):
        raise ValueError(f"Invalid family count for {split}: {n_families}")
    return range(n_families)


def family_number(split: str, seed: int, family_index: int | None) -> int:
    """Standalone draws use the seed as index. Sets use an explicit parent index."""
    if split not in _SPLITS:
        raise ValueError(f"Unknown family split: {split}")
    limit = _SPLITS[split][1]
    if family_index is None:
        return seed if limit is None else seed % limit
    if family_index < 0 or (limit is not None and family_index >= limit):
        raise ValueError(f"Invalid family index for {split}: {family_index}")
    return family_index


def family(suite: str, split: str, seed: int, family_index: int | None = None):
    index = family_number(split, seed, family_index)
    name = f"{suite}_{_SPLITS[split][0]}_{index:06d}"
    return name, random.Random(f"{name}:{seed if family_index is not None else 0}")


def draw_codes(rng: random.Random, n: int) -> list[tuple[int, ...]]:
    """Sample distinct four-digit codes uniformly without replacement."""
    return [
        tuple(256 + (number // (240 ** i)) % 240 for i in range(4))
        for number in rng.sample(range(240 ** 4), n)
    ]


def make_sample(
    kind: str, family_id: str, memory: MemoryContext,
    query: tuple[int, ...], answer: tuple[int, ...], *,
    seq_len: int | None = None, chunk_size: int = 64, meta: dict | None = None,
) -> BatchSample:
    """Serialize the display followed by a query and shifted answer targets.

    Tiny windows retain the history suffix and the entire structured memory.
    Left padding is a separate document and contributes no prediction targets.
    """
    history = [BOS_ID]
    for record in memory.records:
        assert set(record.header_token_ids).isdisjoint(record.payload_token_ids)
        history.extend((REC_HDR_ID, *record.header_token_ids, REC_VAL_ID, *record.payload_token_ids))
    tail = [QUERY_SEP_ID, *query, ANS_ID, *answer]
    if seq_len is None:
        seq_len = len(history) + len(tail) - 1
    start = seq_len + 1 - len(tail)
    if start < 1:
        raise ValueError("seq_len must fit the query, answer and at least one history token")
    pad = max(0, start - len(history))
    tokens = torch.tensor([[PAD_ID] * pad + history[-start:] + tail], dtype=torch.long)
    inputs, targets = tokens[:, :-1], tokens[:, 1:].clone()
    targets[:, :pad] = -100
    mask = torch.zeros_like(inputs, dtype=torch.bool)
    mask[:, -len(answer):] = True
    docs = torch.zeros_like(inputs)
    docs[:, :pad] = -1
    positions = torch.arange(seq_len).unsqueeze(0)
    positions[:, pad:] -= pad
    if memory.isolate_query_segment:
        # Reset the lower encoder too, even when the query shares a physical chunk.
        docs[:, start:] = 1
        positions[:, start:] -= start - pad
        targets[:, start - 1] = -100
    metadata = {"family_id": family_id, **(meta or {})}
    return BatchSample(
        kind=kind, input_ids=inputs, target_ids=targets, answer_mask=mask,
        doc_ids=docs, boundary_pos=positions % chunk_size, family_id=family_id,
        memory=replace(memory, query_start_idx=start, meta=metadata), meta=metadata,
    )
