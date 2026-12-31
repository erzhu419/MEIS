"""Batch-one causal replay for Qwen2-style decoders, without an HF cache dependency.

Every KV is a tuple of (key, value) pairs in [1, KV heads, packed time, dim]
order. Residuals are [1, time, hidden]. Only donor caches use physical *storage*
offsets. Packed attention always uses chronological order, independent of RoPE.
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from time import perf_counter

import torch
from torch.nn import functional as F

from .contracts import Layout, gap_positions
from .layout import (
    apply_rotary,
    build_survivor_indices,
    relative_cos_sin,
    rope_cos_sin,
)


class _Timer:
    """Time consecutive phases, synchronizing a CUDA stream only at the endpoints."""

    def __init__(self, device):
        self.stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        if self.stream is not None:
            self.stream.synchronize()
        self.start = perf_counter()
        self.marks = []
        self.mark("start")

    def mark(self, name):
        if self.stream is None:
            stamp = perf_counter()
        else:
            stamp = torch.cuda.Event(enable_timing=True)
            stamp.record(self.stream)
        self.marks.append((name, stamp))

    def finish(self):
        if self.stream is not None:
            self.marks[-1][1].synchronize()
        result = {"wall_ms": 1000 * (perf_counter() - self.start)}
        for (_, a), (name, b) in zip(self.marks, self.marks[1:]):
            result[name + "_ms"] = a.elapsed_time(b) if self.stream is not None else 1000 * (b - a)
        if self.stream is not None:
            result["cuda_ms"] = self.marks[0][1].elapsed_time(self.marks[-1][1])
        return result


def _kv_bytes(kv):
    return sum(t.nbytes for pair in kv for t in pair)


def _revision(model):
    """Local models without a recorded revision can share only within this instance."""
    return getattr(getattr(model, "config", None), "_commit_hash", None) or f"local-{id(model)}"


def _ids(ids, device):
    ids = torch.as_tensor(ids, dtype=torch.long, device=device)
    if ids.ndim == 1:
        return ids[None]
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("expected IDs shaped [T] or [1,T]")
    return ids


def _tables(model, positions, options):
    """One FP32 table per frame, shared across all layers, including scaled RoPE."""
    core = model.model
    weight = core.embed_tokens.weight
    pos = torch.as_tensor(positions, device=weight.device, dtype=torch.long)
    if options:
        return rope_cos_sin(pos, core.layers[0].self_attn.head_dim, **options)
    # HF selects the result dtype from x. Avoid casting a whole hidden state.
    x = weight.new_empty(1, dtype=torch.float32).expand(1, len(pos), weight.shape[1])
    cos, sin = core.rotary_emb(x, pos[None])
    return cos.reshape(len(pos), cos.size(-1)), sin.reshape(len(pos), sin.size(-1))


def _rephase(k, rotation):
    return apply_rotary(k.float(), *rotation).to(k.dtype)


def _attention(q, k, v, scale):
    n, total = q.size(-2), k.size(-2)
    # SDPA's is_causal is upper-left aligned. A question or tail appended to
    # past KV needs the lower-right triangle. One new query can see every key.
    mask = None
    if 1 < n < total:
        mask = torch.ones((n, total), dtype=torch.bool, device=q.device).tril(total - n)
    groups = q.size(1) // k.size(1)
    if groups > 1 and not q.is_cuda:
        # Keep CPU SDPA on a memory-efficient path even with grouped queries.
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, is_causal=n == total, scale=scale,
        enable_gqa=q.size(1) != k.size(1),
    )


def _run_blocks(
    model, hidden, tables, *, start=0, past=(), capture=(), output=False,
    rotation=None, from_raw=False, last_attention=None,
):
    """Project the pre-block residual, attend in the write frame, store in the read frame."""
    layers = model.model.layers
    n = hidden.size(1)
    states, kv = {}, []
    for i in range(start, len(layers)):
        if i in capture:
            states[i] = hidden
        layer = layers[i]
        attn = layer.self_attn
        if getattr(attn, "sliding_window", None) is not None:
            raise ValueError("causal replay requires full-attention Qwen2 layers")
        x = layer.input_layernorm(hidden)

        def project(proj):
            return proj(x).unflatten(-1, (-1, attn.head_dim)).transpose(1, 2)

        raw = project(attn.k_proj)
        k = apply_rotary(raw, *tables)
        v = project(attn.v_proj)
        if past:
            old_k, old_v = past[i]
            k = torch.cat((old_k, k), dim=2)
            v = torch.cat((old_v, v), dim=2)
        stored_k = k if rotation is None else _rephase(raw if from_raw else k, rotation)
        kv.append((stored_k, v))
        # A refill only needs the last layer's projections.
        if n and (output or i + 1 < len(layers) or len(layers) in capture):
            q = apply_rotary(project(attn.q_proj), *tables)
            scale = getattr(attn, "scaling", attn.head_dim ** -0.5)
            y = _attention(q, k, v, scale)
            if last_attention is not None:
                # Offline readout only. The final question token sees all keys.
                query = q[:, :, -1].float().unflatten(1, (k.size(1), -1))
                scores = query @ k.float().transpose(-1, -2)
                last_attention.append((scores * scale).softmax(-1).mean((0, 1, 2)))
            hidden = hidden + attn.o_proj(y.transpose(1, 2).flatten(2))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    if len(layers) in capture:
        states[len(layers)] = hidden
    return tuple(kv), states, hidden


@torch.no_grad()
def capture_donor_state(model, prefix_ids, *, capture_boundaries=(), page_size=64) -> dict:
    """Capture original physical KV and only the requested pre-block residuals H_b."""
    core = model.model
    boundaries = frozenset(capture_boundaries)
    if page_size < 1 or not boundaries.issubset(range(len(core.layers) + 1)):
        raise ValueError("invalid page size or layer boundary")
    device = core.embed_tokens.weight.device
    timer = _Timer(device)
    ids = _ids(prefix_ids, device)
    positions = torch.arange(ids.size(1), device=device)
    kv, states, _ = _run_blocks(
        model, core.embed_tokens(ids), _tables(model, positions, {}), capture=boundaries,
    )
    timer.mark("prefill")
    return {
        "prefix_ids": tuple(ids[0].tolist()), "page_size": page_size,
        "kv": kv, "hidden_states": states, "model_revision": _revision(model),
        "byte_counts": {"donor_kv": _kv_bytes(kv), "stored_h_b": sum(t.nbytes for t in states.values())},
        "timings_ms": timer.finish(),
    }


def _gather(model, donor, layout, depth, timer, *, stop=None):
    """Select only the charged lower KV and H_b on their storage device, then transfer."""
    device = model.model.embed_tokens.weight.device
    hidden, lower = None, ()
    if depth:
        if (donor is None or donor["model_revision"] != _revision(model)
                or len(donor["kv"]) != len(model.model.layers)):
            raise ValueError("a matching donor_state is required for original or partial KV")
        indices = layout.physical_token_indices[:stop]
        if indices and indices[-1] >= len(donor["prefix_ids"]):
            raise ValueError("selection extends beyond the original donor prefix")
        if tuple(donor["prefix_ids"][i] for i in indices) != layout.packed_token_ids[:stop]:
            raise ValueError("donor token IDs do not match selected survivors")
        index = torch.tensor(indices, device=donor["kv"][0][0].device, dtype=torch.long)
        lower = tuple((k.index_select(2, index), v.index_select(2, index))
                      for k, v in donor["kv"][:depth])
        if depth < len(model.model.layers):
            if depth not in donor["hidden_states"]:
                raise ValueError(f"donor did not capture H_{depth}")
            state = donor["hidden_states"][depth]
            hidden = state.index_select(1, index.to(state.device))
    timer.mark("gather")
    counts = {"gathered_h_b": 0 if hidden is None else hidden.nbytes,
              "lower_kv": _kv_bytes(lower), "h2d": 0}

    def transfer(t):
        if t.device.type == "cpu" and device.type == "cuda":
            counts["h2d"] += t.nbytes
        return t.to(device, non_blocking=True)

    lower = tuple((transfer(k), transfer(v)) for k, v in lower)
    if hidden is not None:
        hidden = transfer(hidden)
    timer.mark("dma")
    return lower, hidden, counts


@torch.no_grad()
def reconstruct_prefix_kv(
    model, layout: Layout, *, donor_state=None, layer_boundary=0, pre_rope_capture=False,
    **rope_kwargs,
) -> dict:
    """Materialize a packed read cache. Full rebuilds never access the donor.

    A and B_static always reuse all donor layers. For a suffix starting at b,
    layers below b use original projections and b projects the gathered H_b.
    Only the update at b sees a new causal context. Setting pre_rope_capture
    rotates raw rebuilt projections directly into the read frame as they stream by.
    """
    core = model.model
    depth = len(core.layers)
    if not 0 <= layer_boundary <= depth:
        raise ValueError("layer_boundary outside model")
    b = depth if layout.layout_name in ("A", "B_static") else layer_boundary
    device = core.embed_tokens.weight.device
    timer = _Timer(device)
    phys = layout.physical_token_indices
    lower, hidden, counts = _gather(model, donor_state, layout, b, timer)
    read, write = layout.read_positions, layout.write_positions
    read_tables = None
    if lower and phys != read:
        read_tables = _tables(model, read, rope_kwargs)
        delta = relative_cos_sin(_tables(model, phys, rope_kwargs), read_tables)
        lower = tuple((_rephase(k, delta), v) for k, v in lower)
    rebuilt = ()
    if b < depth:
        if b == 0:
            hidden = core.embed_tokens(_ids(layout.packed_token_ids, device))
        tables = _tables(model, write, rope_kwargs)
        rotation = None
        if write != read:
            read_tables = read_tables or _tables(model, read, rope_kwargs)
            rotation = read_tables if pre_rope_capture else relative_cos_sin(tables, read_tables)
        rebuilt, _, _ = _run_blocks(
            model, hidden, tables, start=b, rotation=rotation, from_raw=pre_rope_capture,
        )
    timer.mark("replay")
    counts["rebuilt_kv"] = _kv_bytes(rebuilt)
    return {
        "kv": lower + rebuilt, "layout": layout, "layer_boundary": b,
        "rope_kwargs": rope_kwargs, "byte_counts": counts, "timings_ms": timer.finish(),
    }


# The module itself satisfies contracts.ReplayEngine.
reconstruct = reconstruct_prefix_kv


def _same_read_frame(a: Layout, b: Layout):
    return (a.prefix_version == b.prefix_version
            and a.physical_token_indices == b.physical_token_indices
            and a.packed_token_ids == b.packed_token_ids
            and a.read_positions == b.read_positions
            and a.query_start_read_pos == b.query_start_read_pos)


def decode_with_cache(
    model, kv_bundle, question_ids, *, layout: Layout, max_new_tokens=16, greedy=True,
) -> dict:
    """Fixed-length generation. Return all question logits and one prediction per answer ID.

    The question is processed by every layer. A fresh online cache is made by
    concatenation, leaving the supplied packed prefix untouched across calls.
    """
    return _decode(model, kv_bundle, question_ids, layout, max_new_tokens, greedy)


@torch.no_grad()
def _decode(model, kv_bundle, question_ids, layout, max_new_tokens, greedy, last_attention=None):
    core = model.model
    device = core.embed_tokens.weight.device
    timer = _Timer(device)
    if not _same_read_frame(kv_bundle["layout"], layout):
        raise ValueError("packed cache has a different survivor set, version or read frame")
    ids = _ids(question_ids, device)
    n = ids.size(1)
    if not n or max_new_tokens < 0:
        raise ValueError("need a question and a nonnegative generation budget")
    start = layout.query_start_read_pos
    if start + n + max_new_tokens > layout.accepted_context_limit:
        raise ValueError("question and generation exceed the accepted context limit")
    past = kv_bundle["kv"]
    if len(past) != len(core.layers) or any(k.size(2) != len(layout.read_positions) for k, _ in past):
        raise ValueError("packed KV dimensions do not match model and layout")
    positions = torch.arange(start, start + n + max(0, max_new_tokens - 1), device=device)
    cos, sin = _tables(model, positions, kv_bundle.get("rope_kwargs", {}))

    def step(tokens, offset, cache):
        end = offset + tokens.size(1)
        tables = (cos[offset:end], sin[offset:end])
        cache, _, h = _run_blocks(model, core.embed_tokens(tokens), tables, past=cache,
                                  output=True, last_attention=last_attention)
        return model.lm_head(core.norm(h)), cache

    question_logits, past = step(ids, 0, past)
    timer.mark("question")
    logits = question_logits[:, -1:]
    predictions, answers = [], []
    for i in range(max_new_tokens):
        predictions.append(logits)
        if greedy:
            token = logits.argmax(dim=-1)
        else:
            token = torch.multinomial(logits[:, 0].float().softmax(-1), 1)
        answers.append(token)
        if i + 1 < max_new_tokens:
            logits, past = step(token, n + i, past)
    result = torch.cat(predictions, dim=1) if predictions else question_logits[:, :0]
    tokens = tuple(torch.cat(answers, dim=1)[0].tolist()) if answers else ()
    timer.mark("decode")
    return {"answer_tokens": tokens, "question_logits": question_logits, "logits": result,
            "timings_ms": timer.finish()}


def _physical(layout):
    if not layout.write_positions == layout.physical_token_indices == layout.read_positions:
        raise ValueError("activation interventions require physical write and read positions")


def _mask(mask, size, device):
    mask = torch.as_tensor(mask, device=device)
    if mask.shape != (size,) or mask.dtype != torch.bool:
        raise ValueError("expected a boolean mask over packed survivors")
    return mask


def swap_remote_tail_kv(donor_bundle, rebuilt_bundle, remote_mask, tail_mask) -> dict:
    """Four caches keyed by (remote source, tail source). Unmasked sink stays original."""
    a, c = donor_bundle["layout"], rebuilt_bundle["layout"]
    _physical(a)
    _physical(c)
    if not _same_read_frame(a, c):
        raise ValueError("swaps require identical survivors, prefix version and read frame")
    orig, rebuilt = donor_bundle["kv"], rebuilt_bundle["kv"]
    if len(orig) != len(rebuilt) or any(
        x.shape != y.shape or x.dtype != y.dtype or x.device != y.device
        for ab, cd in zip(orig, rebuilt) for x, y in zip(ab, cd)
    ):
        raise ValueError("incompatible KV blocks")
    n, device = len(a.read_positions), orig[0][0].device
    remote = _mask(remote_mask, n, device)
    tail = _mask(tail_mask, n, device)
    if (remote & tail).any():
        raise ValueError("remote and tail masks overlap")
    swaps = {}
    for r in ("orig", "C"):
        for t in ("orig", "C"):
            take_c = ((remote & (r == "C")) | (tail & (t == "C")))[None, None, :, None]
            kv = tuple((torch.where(take_c, ck, ak), torch.where(take_c, cv, av))
                       for (ak, av), (ck, cv) in zip(orig, rebuilt))
            swaps[r, t] = {"layout": a, "kv": kv, "rope_kwargs": donor_bundle.get("rope_kwargs", {})}
    return swaps


@torch.no_grad()
def reconstruct_tail_only(model, layout: Layout, *, donor_state, tail_mask) -> dict:
    """Causally refill a trailing packed suffix conditioned on selected original KV."""
    _physical(layout)
    core = model.model
    device = core.embed_tokens.weight.device
    timer = _Timer(device)
    phys = layout.physical_token_indices
    tail = _mask(tail_mask, len(phys), "cpu")
    split = len(phys) - int(tail.sum())
    if tail[:split].any():
        raise ValueError("tail must be a contiguous suffix of the packed sequence")
    past, _, counts = _gather(model, donor_state, layout, len(core.layers), timer, stop=split)
    kv = past
    if split < len(phys):
        ids = _ids(layout.packed_token_ids[split:], device)
        tables = _tables(model, phys[split:], {})
        kv, _, _ = _run_blocks(model, core.embed_tokens(ids), tables, past=past)
    counts["rebuilt_kv"] = _kv_bytes(kv) - counts["lower_kv"]
    timer.mark("replay")
    return {"kv": kv, "layout": layout, "byte_counts": counts, "timings_ms": timer.finish()}


def reconstruct_with_initial_reuse(model, layout: Layout, *, donor_state) -> dict:
    """Exact C optimization. Reuse ends at the first changed token or predecessor set."""
    _physical(layout)
    split = 0
    for pos, token, original in zip(layout.physical_token_indices, layout.packed_token_ids,
                                    donor_state["prefix_ids"]):
        if pos != split or token != original:
            break
        split += 1
    tail = torch.arange(len(layout.packed_token_ids)) >= split
    result = reconstruct_tail_only(model, layout, donor_state=donor_state, tail_mask=tail)
    result["reused_tokens"] = split
    result["cache_key"] = layout.cache_key(donor_state["model_revision"], layer_boundary=0)
    return result


def permute_internal_gaps(
    indices: Sequence[int], next_position: int, *, seed=401,
) -> tuple[tuple[int, ...], int]:
    """Shuffle positive gaps between runs, keeping the first and last runs anchored."""
    positions, end = gap_positions(indices, next_position)
    gaps = [b - a - 1 for a, b in zip(positions, positions[1:])]
    positive = [g for g in gaps if g]
    shuffled = positive.copy()
    random.Random(seed).shuffle(shuffled)
    if shuffled == positive and len(set(positive)) > 1:
        shuffled = shuffled[1:] + shuffled[:1]
    sizes = iter(shuffled)
    for i, gap in enumerate(gaps):
        positions[i + 1] = positions[i] + 1 + (next(sizes) if gap else 0)
    return tuple(positions), end


def compress_remote_to_tail_gap(
    indices: Sequence[int], next_position: int, tail_start: int, *, gap_cap=0,
) -> tuple[tuple[int, ...], int]:
    """Cap only the gap before packed index tail_start, moving the query with the tail."""
    positions, end = gap_positions(indices, next_position)
    if not 0 < tail_start < len(positions) or not isinstance(gap_cap, int) or gap_cap < 0:
        raise ValueError("need a nonempty remote and tail, and a nonnegative gap cap")
    gap = positions[tail_start] - positions[tail_start - 1] - 1
    shift = max(0, gap - gap_cap)
    return tuple(positions[:tail_start] + [p - shift for p in positions[tail_start:]]), end - shift


def _ascii_ids(text):
    # Qwen byte-level vocabulary, one token per character to keep page lengths
    # independent of BPE merges. Only printable ASCII and line feeds occur.
    return tuple(198 if ch == "\n" else 220 if ch == " " else ord(ch) - 33 for ch in text)


def generate_diag256_scenes(seed=401, seq_len=4096, page_size=64) -> list[dict]:
    """Generate independent two-hop lookups with a one-digit answer and foil.

    The whole archive contains both links. In incomplete routes the second
    link is replaced by a full unrelated record page. Only prefix_ids and
    question_ids are selector inputs. All other fields are harness metadata.
    """
    if page_size < 8 or seq_len < 8 * page_size:
        raise ValueError("diagnostic needs at least eight pages of at least eight tokens")
    rng = random.Random(seed)
    cells = [(complete, sim) for complete in (True, False) for sim in ("low", "high")] * 64
    rng.shuffle(cells)
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    used = set()

    def fresh_key(unlike=None):
        while True:
            key = "".join(rng.choices(alphabet, k=3))
            if unlike and any(a == b for a, b in zip(unlike, key)):
                continue
            if key not in used:
                used.add(key)
                return key

    def filler():
        # Lowercase background keys cannot introduce another binding of a query key.
        return "".join(rng.choices(alphabet.lower(), k=3)) + f"={rng.randrange(10)}"

    scenes = []
    for number, (complete, similarity) in enumerate(cells):
        subject, link = fresh_key(), fresh_key()
        # Match two of three characters in the high-similarity cell and none
        # in the low cell. Both foils encode a different digit.
        if similarity == "high":
            choices = [link[:i] + c + link[i + 1:] for i in range(3) for c in alphabet]
            distractor = rng.choice([key for key in choices if key not in used])
            used.add(distractor)
        else:
            distractor = fresh_key(unlike=link)
        answer, foil = rng.sample("0123456789", 2)
        # Reserve the first and last pages, plus space before the tail.
        first, second, decoy, replacement = rng.sample(range(1, seq_len // page_size - 2), 4)
        records = {
            first: f"{subject}={link}", second: f"{link}={answer}",
            decoy: f"{distractor}={foil}", replacement: f"{fresh_key(unlike=link)}={rng.randrange(10)}",
        }
        prefix = []
        for page in range((seq_len + page_size - 1) // page_size):
            rows = [records.get(page) or filler()]
            rows.extend(filler() for _ in range(page_size // 8 - 1))
            text = "\n".join(row.ljust(7) for row in rows)
            prefix.extend(_ascii_ids(text.ljust(page_size - 1) + "\n"))
        selected = tuple(sorted((first, second if complete else replacement, decoy)))
        phys = build_survivor_indices(seq_len, selected, page_size=page_size,
                                      sink_tokens=page_size, local_window=page_size)
        scenes.append({
            "scene_id": f"diag256-{seed}-{number}", "complete": complete, "similarity": similarity,
            "prefix_ids": tuple(prefix[:seq_len]),
            "question_ids": _ascii_ids(f"Follow both links. Reply with one digit.\n{subject}="),
            "answer_ids": _ascii_ids(answer), "foil_ids": _ascii_ids(foil),
            "evidence_pages": (first, second), "distractor_page": decoy,
            "evidence_indices": tuple(page * page_size + i for page in (first, second)
                                      for i in range(len(records[page]))),
            "replacement_page": replacement, "selected_pages": selected,
            "physical_indices": phys, "tail_start": len(phys) - page_size,
        })
    return scenes


def score_diag256_scene(model, kv_bundle, scene) -> dict:
    """Offline one-token exact match, gold-minus-foil logit and evidence attention.

    Average mass across heads and layers at the final question token. Only
    retained characters of the two evidence records contribute to the mass.
    """
    layout = kv_bundle["layout"]
    attention = []
    result = _decode(model, kv_bundle, scene["question_ids"], layout, 1, True, attention)
    logits = result["logits"][0, 0].float()
    evidence = set(scene["evidence_indices"])
    columns = [i for i, p in enumerate(layout.physical_token_indices) if p in evidence]
    mass = torch.stack(attention)[:, columns].sum(-1).mean()
    return {
        "exact": result["answer_tokens"] == tuple(scene["answer_ids"]),
        "answer_margin": (logits[scene["answer_ids"][0]] - logits[scene["foil_ids"][0]]).item(),
        "evidence_mass": mass.item(),
    }
