"""R6_FrozenQwenCanary. Train and measure v3 routing on frozen features.

Adjacent rows share an archive and independent questions. The first four
queries ask for the live binding at M_I, M_B, M_D and M_F. The next four
probe an unrelated binding at those cuts. The last asks for a snapshot of
the initial binding at M_F. Only the evaluator owns the two codebooks.

paired_route_acc requires both final live pages. unrelated_ctrl_acc scores
each world's final control, and route_exact_acc scores all nine top-1 page
decisions per world. A stop or fallback misses. Per-length timings split
batch construction and frozen extraction, optional frontend projection,
and warmed executor forwards on cached features (including the trace).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import random
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .bench_suite import Targets
from .interface import Config, FrozenStreams, Kind, PublicBatch
from .metrics import TelemetryAccumulator, compute_summary_metrics
from .train_eval import (
    ARMS, _atomic_output, _autocast, _candidate_spans, _clock, _resolve_amp, _write_json,
    build_arm, compute_total_loss,
)

R6_CONFIG = Config(page=64, local_window=512, top_pages=1)
_LIVE, _CONTROL, _COPY = 3, 7, 8
_SYNTHETIC_DIM = 16


@dataclass(frozen=True)
class R6Pair:
    """Raw CPU fixture. Keep this and all supervision outside the executor.

    The sink and directive page in prefix_ids are untrusted. Only the two
    public notices in directives [2,K] can update the writer on that page.
    Each payload position begins a four-token private record.
    """

    prefix_ids: Tensor
    payload_positions: Tensor
    initial_end: int
    directive_start: int
    directives: Tensor
    questions: tuple[tuple[int, ...], ...]  # live, unrelated, snapshot
    neutral_page: Tensor
    context_mask: tuple[int, ...]
    lexical_mask: int
    gold_pages: tuple[int, int, int]  # initial, revised, unrelated
    fresh_payloads: Tensor
    fresh_answers: Tensor            # [2,4] private live answers after rebinding


def _archive_length(length: int, cfg: Config, synthetic: bool) -> int:
    # KVBind scores every complete page containing any remote tokens. In
    # short offline fixtures the archive can overlap the local window.
    pages = math.ceil((length - cfg.local_window) / cfg.page)
    if synthetic:
        pages = max(6, pages)
    return min(pages, length // cfg.page) * cfg.page


def make_synthetic_r6_pair(
    *, seq_len: int = 512, cfg: Config = R6_CONFIG, seed: int = 1,
) -> R6Pair:
    """Make a matched reaffirmation/revision pair with shuffled public keys."""
    p = cfg.page
    remote = _archive_length(seq_len, cfg, True) // p
    if p < 8 or remote < 6:
        raise ValueError("synthetic R6 needs at least six pages of at least eight tokens")
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(rng.getrandbits(63))
    ids = torch.randint(8, 24, (seq_len,), generator=gen)
    initial = min(remote - 2, max(4, 9 * seq_len // (16 * p) - 1))
    notice = rng.randrange(initial + 1, remote)
    count = min(initial - 1, max(4, seq_len // 256), 32)
    pages = rng.sample(range(1, initial), count)
    vaults = rng.sample(range(64, 192), count)
    entity, other = rng.sample(range(32, 64), 2)
    positions = torch.tensor(pages) * p + 3
    codes = torch.tensor(rng.sample(range(1 << 24), count * 2))
    codes = 256 + ((codes[:, None] >> (6 * torch.arange(4))) & 63)
    ids[positions - 2] = torch.tensor(vaults)
    ids[positions - 1] = 1
    ids[positions[:, None] + torch.arange(4)] = codes[:count]
    register = [(entity, vaults[0]), (other, vaults[2])]
    rng.shuffle(register)
    start = initial * p + 1
    ids[start:start + 5] = torch.tensor([2, *register[0], *register[1]])
    directives = torch.tensor([[entity, 3, vaults[i], 4, vaults[1 - i]] for i in (0, 1)])
    return R6Pair(
        prefix_ids=ids, payload_positions=positions, initial_end=start + 5,
        directive_start=notice * p + 1, directives=directives,
        questions=((5, entity), (5, other), (6, entity)),
        neutral_page=torch.zeros(p, dtype=torch.long), context_mask=(0,) * 4, lexical_mask=7,
        gold_pages=(pages[0], pages[1], pages[2]),
        fresh_payloads=codes[count:], fresh_answers=codes[count:count + 2],
    )


def _qwen_pair(tokenizer, length: int, cfg: Config, split: str, seed: int, index: int) -> R6Pair:
    # Use only the stateless generator. No v2 panels, manifests or caches.
    from remapkv.regime2 import stage0a_benchmark as bench

    # Short, packed archives can place two records on one page. In that
    # case resample the layout so the control really tests a third address.
    for attempt in range(64):
        pair = bench.make_pair(tokenizer, length, split, seed + attempt, index=index,
                               page_size=cfg.page, local_window=cfg.local_window)
        c, r = pair.control_doc, pair.revision_doc
        pages = (c.gold_page, r.gold_page, c.unrelated_gold_page)
        if len(set(pages)) == 3:
            break
    else:
        raise ValueError("cannot fit distinct R6 target and unrelated pages")
    begin, end = c.directive_start, c.directive_end
    if (c.prefix_ids[:begin] != r.prefix_ids[:begin] or c.prefix_ids[end:] != r.prefix_ids[end:]
            or c.question_ids != r.question_ids or c.unrelated_question_ids != r.unrelated_question_ids):
        raise ValueError("unmatched R6 worlds")
    fresh = bench.rebind_archive_payloads(pair, tokenizer, f"v3/r6/rebind/{seed}/{index}")
    positions = torch.tensor(pair.payload_positions)
    rebound = torch.tensor(fresh.control_doc.prefix_ids)[positions[:, None] + torch.arange(4)]
    neutral = bench._fill(tokenizer, cfg.page, random.Random("v5.2/neutral"))[1]
    x = tokenizer.encode("X", add_special_tokens=False)
    if len(x) != 1 or tokenizer.decode(x * 4) != "XXXX":
        raise ValueError("R6 requires an individual lexical X token")
    snapshot = c.question.replace("active 4-digit", "initial 4-digit")
    return R6Pair(
        prefix_ids=torch.tensor(c.prefix_ids), payload_positions=positions,
        initial_end=c.initial_span[1], directive_start=begin,
        directives=torch.tensor([w.prefix_ids[begin:end] for w in (c, r)]),
        questions=(c.question_ids, c.unrelated_question_ids, bench._encode(tokenizer, snapshot)),
        neutral_page=torch.tensor(neutral), context_mask=pair.mask_ids, lexical_mask=x[0],
        gold_pages=pages, fresh_payloads=rebound,
        fresh_answers=torch.tensor([fresh.control_doc.answer_ids, fresh.revision_doc.answer_ids]),
    )


def _load_qwen(path: Path, device: torch.device):
    from transformers import AutoTokenizer, Qwen2Model

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = Qwen2Model.from_pretrained(
        path, local_files_only=True, dtype=dtype, attn_implementation="sdpa",
    )
    if len(model.layers) <= 12:
        raise ValueError("R6 needs a Qwen2 backbone with decoder layer 12")
    # R6 exits after decoder block 12; dropping unused trailing layers avoids
    # ~1 GiB of dead VRAM on 12 GiB GPUs without changing any activation.
    del model.layers[13:]
    model = model.to(device).requires_grad_(False).eval()
    return tokenizer, model


class _EarlyExit(Exception):
    """The frozen decoder has produced the last feature R6 needs."""


def _encode_sm75_h12(context: Tensor, backbone) -> Tensor:
    """Run layers 0..12 with chunked causal SDPA to avoid SM75 12 GiB GQA fallback."""
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    from .sota_bench.sparse_qwen import _causal_prefill

    batch, seq_len = context.shape
    hidden = backbone.embed_tokens(context)
    position_ids = torch.arange(seq_len, device=context.device).unsqueeze(0)
    cos, sin = backbone.rotary_emb(hidden, position_ids)
    for layer in backbone.layers[:13]:
        residual = hidden
        normed = layer.input_layernorm(hidden)
        attn = layer.self_attn
        head_dim = attn.head_dim
        q = attn.q_proj(normed).view(batch, seq_len, -1, head_dim).transpose(1, 2)
        k = attn.k_proj(normed).view(batch, seq_len, -1, head_dim).transpose(1, 2)
        v = attn.v_proj(normed).view(batch, seq_len, -1, head_dim).transpose(1, 2)
        if getattr(attn, "q_norm", None) is not None:
            q = attn.q_norm(q.transpose(1, 2)).transpose(1, 2)
        if getattr(attn, "k_norm", None) is not None:
            k = attn.k_norm(k.transpose(1, 2)).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        out = _causal_prefill(q, k, v).transpose(1, 2).reshape(batch, seq_len, -1)
        hidden = residual + attn.o_proj(out)
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return hidden


def _encode(context: Tensor, lexical: Tensor, backbone, table: Tensor | None) -> Tensor:
    """Capture zero-based decoder block 12 and the separate lexical embedding."""
    if table is None and context.is_cuda and context.size(0) > 1 and context.size(1) > 4096:
        # Encode long GPU prefixes row-by-row to avoid doubling 16K inference
        # activation peaks while remaining bit-identical in eval mode.
        return torch.cat(
            [_encode(context[i:i + 1], lexical[i:i + 1], backbone, None)
             for i in range(context.size(0))],
            dim=0,
        )
    if table is not None:
        # Fixed lookup + causal prefix context. A misplaced private token would
        # contaminate later features, just as with a contextual encoder.
        x = table[context]
        length = torch.arange(1, x.size(1) + 1, device=x.device)
        h12 = x + x.cumsum(1) / length[:, None]
        h0 = table[lexical]
    elif (context.is_cuda and context.size(1) > 4096
          and torch.cuda.get_device_capability(context.device)[0] < 8):
        h12 = _encode_sm75_h12(context, backbone)
        h0 = backbone.get_input_embeddings()(lexical)
    else:
        captured = []

        def capture(_layer, _args, output):
            captured.append(output[0] if isinstance(output, tuple) else output)
            raise _EarlyExit

        hook = backbone.layers[12].register_forward_hook(capture)
        try:
            backbone(input_ids=context, use_cache=False, output_hidden_states=False)
        except _EarlyExit:
            pass
        finally:
            hook.remove()
        h12, = captured
        h0 = backbone.get_input_embeddings()(lexical)
    return torch.cat((h12, h0), -1)


def _pair_streams(pair: R6Pair, cfg: Config, archive: int, encode, device):
    p, t = cfg.page, pair.prefix_ids.numel()
    start = pair.directive_start
    stop = start + pair.directives.size(1)
    page = start // p
    lo, hi = page * p, (page + 1) * p
    positions = pair.payload_positions
    if (pair.directives.size(0) != 2 or not 0 < pair.initial_end <= lo <= start < stop <= hi <= archive
            or not positions.numel() or (positions < p).any() or (positions + 4 > pair.initial_end).any()
            or (positions % p + 4 > p).any()):
        raise ValueError("invalid R6 record, directive page or exclusive cut")

    # Redact before contextualization, including every distractor and both
    # excluded physical pages. Neutral address features share no private KV.
    context = pair.prefix_ids.clone()
    context[:p] = context[lo:hi] = pair.neutral_page
    slots = positions[:, None] + torch.arange(4)
    context[slots] = torch.tensor(pair.context_mask)
    lexical = context.clone()
    lexical[slots] = pair.lexical_mask
    neutral = encode(context[None], lexical[None])
    # Only the authorized notice is visible to the writer. Its continuation
    # always comes from the common neutral prefill (evicted directive).
    ctx = context[:hi].repeat(2, 1)
    lex = lexical[:hi].repeat(2, 1)
    ctx[:, start:stop] = lex[:, start:stop] = pair.directives
    writer = neutral.expand(2, -1, -1).clone()
    writer[:, lo:hi] = encode(ctx, lex)[:, lo:hi]
    excluded = torch.zeros(archive // p, dtype=torch.bool, device=device)
    excluded[0] = excluded[page] = True
    cuts = (pair.initial_end, start, stop, t)
    return writer, neutral[:, :archive].expand(2, -1, -1), excluded, (*cuts, *cuts, t)


@torch.no_grad()
def build_r6_public_batch(
    pairs: Sequence[R6Pair], cfg: Config = R6_CONFIG, *,
    device: str | torch.device = "cpu", backbone=None,
) -> tuple[PublicBatch, dict]:
    """Encode raw matched pairs. A missing backbone selects the fixed CPU/GPU mock."""
    if not pairs or cfg.top_pages != 1:
        raise ValueError("R6 requires matched pairs and top_pages=1")
    length = pairs[0].prefix_ids.numel()
    if any(pair.prefix_ids.shape != (length,) for pair in pairs):
        raise ValueError("all R6 pairs must have the same prefix length")
    archive = _archive_length(length, cfg, backbone is None)
    table = None
    if backbone is None:
        table = torch.randn(512, _SYNTHETIC_DIM, generator=torch.Generator().manual_seed(625)).to(device)

    def encode(ctx, lex):
        return _encode(ctx.to(device), lex.to(device), backbone, table)

    rows = [_pair_streams(pair, cfg, archive, encode, device) for pair in pairs]
    writers, neutral, excluded, cuts = zip(*rows)
    cut = torch.tensor(cuts, device=device).repeat_interleave(2, 0)
    n, q = cut.shape
    # Right padding cannot affect an earlier causal question token. Each
    # question is a separate sequence with positions starting at zero.
    prompts = [torch.tensor(ids) for pair in pairs for ids in pair.questions]
    ids = torch.nn.utils.rnn.pad_sequence(prompts, batch_first=True)
    valid = torch.arange(ids.size(1))[None] < torch.tensor([len(x) for x in prompts])[:, None]
    question = encode(ids, ids).masked_fill(~valid.to(device)[..., None], 0)
    order = [0] * 4 + [1] * 4 + [2]

    def schedule(x):
        return x.unflatten(0, (len(pairs), 3))[:, order].repeat_interleave(2, 0)

    streams = FrozenStreams(
        torch.cat(writers), torch.cat(neutral), schedule(question), schedule(valid.to(device)),
        torch.stack(excluded).repeat_interleave(2, 0),
    )
    budget = torch.tensor([1., float(cfg.page)], device=device)
    public = PublicBatch(
        tokens=None, frozen=streams, cut=cut, valid=torch.ones_like(cut, dtype=torch.bool),
        goal_id=torch.zeros_like(cut), preference=torch.full((n, q, 3), 1/3, device=device),
        group_id=torch.arange(q, device=device).expand(n, q),
        budget=budget.expand(n, q, 2),
        archive_end=torch.full((n,), archive, device=device),
    )
    public.check_shapes()

    # Build supervision only after closing the public interface. R6 fits
    # routes and plugin auxiliaries. The private decoder is outside v3.
    labels = []
    for pair in pairs:
        initial, revised, unrelated = pair.gold_pages
        for live in (initial, revised):
            labels.append([initial, initial, live, live, *([unrelated] * 4), initial])
    gold = torch.tensor(labels, device=device)
    if ((gold < 1).any() or ((gold + 1) * cfg.page > cut.minimum(public.archive_end[:, None])).any()
            or streams.excluded.gather(1, gold).any()):
        raise ValueError("R6 supervision must point to complete eligible pages")
    spans = torch.stack((gold, gold + 1), -1).unsqueeze(2) * cfg.page
    answers = gold.new_full((n, q, cfg.n_slots), -100)
    targets = Targets(
        regime="r6", answers=answers, slot_mask=answers.ne(-100),
        is_public=torch.zeros_like(public.valid), gold_pages=gold, accept_spans=spans,
        event_labels=None, slice_id=torch.tensor(order, device=device).expand(n, q), meta={},
    )
    return public, {
        "targets": targets, "gold_pages": gold,
        "fresh_payloads": torch.stack([pair.fresh_payloads for pair in pairs]),
        "fresh_answers": torch.stack([pair.fresh_answers for pair in pairs]),
        "payload_positions": torch.stack([pair.payload_positions for pair in pairs]),
    }


def make_synthetic_r6_batch(
    *, batch_pairs: int = 1, seq_len: int = 512, cfg: Config = R6_CONFIG,
    seed: int = 1, device: str | torch.device = "cpu",
) -> tuple[PublicBatch, dict]:
    """Generate deterministic adjacent matched worlds without model dependencies."""
    pairs = [make_synthetic_r6_pair(seq_len=seq_len, cfg=cfg, seed=seed + i)
             for i in range(batch_pairs)]
    return build_r6_public_batch(pairs, cfg, device=device)


def _rms_norm(x: Tensor) -> Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


class KVBind16Frontend(nn.Module):
    """Page-local KVBind frontend, retaining the kvbind16 CLI name.

    input_dim is the width of one backbone stream. Only the contextual
    features control attention. Lexical values share fixed projections
    between writer and questions (entity) or archive (address).
    """

    def __init__(self, input_dim: int, cfg: Config = R6_CONFIG, seed: int = 1):
        super().__init__()
        self.page = cfg.page
        width = cfg.width
        # Arm constructors consume different numbers of random draws. Isolate
        # both the learned initialization and the frozen lexical bases.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.register_buffer("entity", nn.init.orthogonal_(torch.empty(width, input_dim)))
            self.register_buffer("address", nn.init.orthogonal_(torch.empty(width, input_dim)))
            self.control = nn.Linear(input_dim, width, bias=False)
            self.binding_qk = nn.Linear(width, 4 * width, bias=False)
            self.binding_out = nn.Linear(2 * width, width, bias=False)
            self.address_gate = nn.Linear(input_dim, 1)
            self.question_gate = nn.Linear(input_dim, 1, bias=False)
            self.notice_gate = nn.Linear(width, 1)
            self.notice_out = nn.Linear(width, width, bias=False)
            # Start with uniform notice and question pools. The identity
            # residual carries early tokens to the endpoint from step zero.
            nn.init.xavier_uniform_(self.binding_qk.weight)
            nn.init.zeros_(self.notice_gate.weight)
            nn.init.zeros_(self.notice_gate.bias)
            nn.init.eye_(self.notice_out.weight)
            nn.init.zeros_(self.question_gate.weight)
        past = torch.ones(self.page, self.page, dtype=torch.bool).tril(-1)
        self.register_buffer("causal", past, persistent=False)

    def _split(self, x):
        control, identity = x.chunk(2, dim=-1)
        return (_rms_norm(control).to(self.control.weight.dtype),
                _rms_norm(identity).to(self.entity.dtype))

    def _writer(self, packed):
        n, length, _ = packed.shape
        control, identity = self._split(packed)
        context = self.control(control)
        width = context.size(-1)
        # One head binds entities, one binds addresses. Reset at every page
        # so the notice cannot propagate into the common continuation.
        values = torch.stack((F.linear(identity, self.entity),
                              F.linear(identity, self.address)), dim=2)
        pad = -length % self.page
        if pad:
            values = F.pad(values, (0, 0, 0, 0, 0, pad))
            context = F.pad(context, (0, 0, 0, pad))
        context = context.reshape(-1, self.page, width)
        values = values.reshape(-1, self.page, 2, width).transpose(1, 2)
        query, key = self.binding_qk(context).reshape(-1, self.page, 2, 2, width).unbind(2)
        # The first token has no predecessors. Skip its all-masked softmax
        # entirely and retain the current lexical value via the residual.
        past = F.scaled_dot_product_attention(
            query.transpose(1, 2)[:, :, 1:], key.transpose(1, 2), values,
            attn_mask=self.causal[1:],
        )
        bound = (values + F.pad(past, (0, 0, 1, 0))).transpose(1, 2)
        writer = context + self.binding_out(bound.flatten(2))
        # Mask only future keys here. Each prefix includes its current token,
        # and right padding cannot contribute to any retained position.
        logits = self.notice_gate(context).float().transpose(1, 2)
        weights = logits.masked_fill(self.causal.T, -torch.inf).softmax(-1)
        notice = weights.to(writer.dtype) @ writer
        writer = writer + self.notice_out(notice)
        return writer.reshape(n, length + pad, width)[:, :length]

    def forward(self, streams: FrozenStreams) -> FrozenStreams:
        writer = self._writer(streams.writer)
        ctrl, lex = self._split(streams.neutral_address)
        # Scale each page to unit mean weight, excluding any right padding.
        logits = self.address_gate(ctrl).squeeze(-1).float()
        pad = -logits.size(1) % self.page
        if pad:
            logits = F.pad(logits, (0, pad), value=-torch.inf)
        logits = logits.unflatten(1, (-1, self.page))
        page_len = logits.isfinite().sum(-1, keepdim=True) if pad else self.page
        scales = (logits.softmax(-1) * page_len).flatten(1)[:, :lex.size(1)]
        values = F.linear(lex, self.address)
        neutral = (scales[..., None] * values).to(values.dtype)

        valid = streams.question_valid
        ctrl, lex = self._split(streams.questions.masked_fill(~valid[..., None], 0))
        # Bound the logit gap before masking so a shared prompt token cannot
        # drive the distinct entity tokens' softmax weights to zero.
        logits = self.question_gate(ctrl).squeeze(-1).float()
        logits = (2. * torch.tanh(logits / 2.)).masked_fill(~valid, -torch.inf)
        # If a whole prompt is padding, its masked lexical values pool to zero.
        weights = logits.masked_fill(~valid.any(-1, keepdim=True), 0.).softmax(-1)
        questions = (weights[..., None] * F.linear(lex, self.entity)).sum(2, keepdim=True)
        pooled_valid = torch.ones_like(questions[..., 0], dtype=torch.bool)
        return FrozenStreams(writer, neutral, questions, pooled_valid, streams.excluded)


def _live_eligible(public: PublicBatch, page: int) -> Tensor:
    streams = public.frozen
    count = streams.neutral_address.size(1) // page
    end = (torch.arange(count, device=public.cut.device) + 1) * page
    limit = public.cut[:, _LIVE].minimum(public.archive_end)
    return (end <= limit[:, None]) & ~streams.excluded[:, :count]


def _question_cosine(questions: Tensor, valid: Tensor) -> Tensor:
    # In legacy mode reproduce the valid-token mean. KVBind has one pooled
    # token already. Snapshot and live deliberately refer to the same entity.
    valid = valid[..., None]
    pooled = questions.float().masked_fill(~valid, 0).sum(2) / valid.sum(2).clamp_min(1)
    return F.cosine_similarity(pooled[:, _LIVE], pooled[:, _CONTROL], dim=-1)


@dataclass
class _LiveMemory:
    live_remapped: Tensor | None = None
    pages: Tensor | None = None


@contextmanager
def _capture_live_memory(model, public: PublicBatch, args):
    """Keep the training forward's remapped live query and pre-expansion pages."""
    if not model.training or not (args.lambda_final_ce or args.lambda_pair):
        yield None
        return

    captured = _LiveMemory()
    memory = model.memory
    remap = memory.remap
    inherited = "remap" not in vars(memory)

    def capture_remap(*inputs, **kwargs):
        result = remap(*inputs, **kwargs)
        # All R6 queries are valid and have distinct groups, so the executor
        # routes the full [N, Q] schedule in row-major order.
        captured.live_remapped = result[0].unflatten(0, public.cut.shape)[:, _LIVE]
        return result

    def capture_pages(_module, _inputs, pages):
        captured.pages = pages

    hook = model.page_norm.register_forward_hook(capture_pages)
    try:
        memory.remap = capture_remap
        yield captured
    finally:
        hook.remove()
        if inherited:
            del memory.remap
        else:
            memory.remap = remap


def _live_page_scores_from_memory(live_remapped: Tensor, pages: Tensor, eligible: Tensor) -> Tensor:
    """Score all eligible pages independently of the routing beam."""
    scores = 10.0 * F.cosine_similarity(live_remapped.float()[:, None, :], pages.float(), dim=-1)
    return scores.masked_fill(~eligible, -torch.inf)


def _other_world(x: Tensor) -> Tensor:
    return x.view(-1, 2).flip(1).reshape(-1)


def _frontend_loss(public: PublicBatch, gold: Tensor, args, captured: _LiveMemory | None) -> Tensor:
    """Supervise only after routing. No label enters the frontend or executor."""
    loss = public.budget.new_zeros(())
    # Zero archive capacity skips page_norm and has no page supervision.
    if captured is not None and captured.pages is not None:
        assert captured.live_remapped is not None
        eligible = _live_eligible(public, args.page)[:, :captured.pages.size(1)]
        scores = _live_page_scores_from_memory(captured.live_remapped, captured.pages, eligible)
        live = gold[:, _LIVE]
        if args.lambda_final_ce:
            loss = loss + args.lambda_final_ce * F.cross_entropy(scores, live)
        if args.lambda_pair:
            rows = torch.arange(len(live), device=live.device)
            margin = scores[rows, live] - scores[rows, _other_world(live)]
            loss = loss + args.lambda_pair * F.softplus(1. - margin).mean()
    if args.lambda_qdiv:
        cosine = _question_cosine(public.frozen.questions, public.frozen.question_valid)
        loss = loss + args.lambda_qdiv * cosine.relu().square().mean()
    return loss


def _step_lr(step: int, steps: int, warmup: int, lr: float) -> float:
    """One-based update index. Zero warmup preserves the constant schedule."""
    if not warmup:
        return lr
    if step <= warmup:
        return lr * step / warmup
    progress = (step - warmup) / (steps - warmup)
    return lr * (0.1 + 0.45 * (1. + math.cos(math.pi * progress)))


def _train(model, batch, args, device, amp, frontend=None):
    params = list(model.parameters())
    hierarchical = args.frozen_frontend == "kvbind_hier"
    if frontend is not None:
        frontend.train()
        params.extend(frontend.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=amp == "fp16")
    topology = type(model.topology).__module__.rsplit(".", 1)[-1]
    model.train()
    start = _clock(device)
    last_loss = grad_norm = None
    aux_diag = {}
    lengths = (length for count, length in args.curriculum for _ in range(count))
    for step, length in enumerate(lengths, start=1):
        public, meta = batch("train", length, (step - 1) * args.batch_pairs, args.batch_pairs)
        optimizer.param_groups[0]["lr"] = _step_lr(step, args.steps, args.warmup_steps, args.lr)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            if hierarchical:
                r_query, pages, stats = frontend(public)
                if step > args.route_warmup_steps:
                    result = model.forward_preencoded(public, r_query, pages, return_trace=True)
                    spans = _candidate_spans(result.route, model.cfg, public, topology)
                    loss = compute_total_loss(result, meta["targets"], model.cfg, lambda_route=1.,
                                              candidate_spans=spans)
                else:
                    result = None
                    loss = r_query.new_zeros(())
            else:
                if frontend is not None:
                    public = replace(public, frozen=frontend(public.frozen))
                with _capture_live_memory(model, public, args) as captured:
                    result = model(public, return_trace=True)
                spans = _candidate_spans(result.route, model.cfg, public, topology)
                loss = compute_total_loss(result, meta["targets"], model.cfg, lambda_route=1.,
                                          candidate_spans=spans)
        if hierarchical:
            aux, aux_diag = frontend.compute_aux_loss(
                r_query, pages, stats, public, meta["gold_pages"], page=model.cfg.page,
                lambda_final_ce=args.lambda_final_ce, lambda_pair=args.lambda_pair,
                lambda_qdiv=args.lambda_qdiv, lambda_sparse=args.lambda_sparse,
                step=step, warmup_steps=args.warmup_steps,
            )
            loss = loss + aux
            del r_query, pages, stats, aux
        else:
            if frontend is not None:
                loss = loss + _frontend_loss(public, meta["gold_pages"], args, captured)
            del captured
        if not torch.isfinite(loss):
            raise ValueError(f"non-finite R6 loss at step {step}")
        scaler.scale(loss).backward()
        if args.grad_clip or step == args.steps:
            scaler.unscale_(optimizer)
            if args.grad_clip:
                norm = nn.utils.clip_grad_norm_(params, args.grad_clip)
            else:
                norm = torch.stack([p.grad.norm() for p in params if p.grad is not None]).norm()
            if step == args.steps:
                last_loss, grad_norm = loss.item(), norm.item()
        scaler.step(optimizer)
        scaler.update()
        del public, result, loss
    training = dict(train_sec=_clock(device) - start, last_loss=last_loss, grad_norm=grad_norm)
    if hierarchical:
        for key in ("aux_ce", "aux_pair", "aux_qdiv", "aux_sparse"):
            training[f"last_{key}"] = aux_diag.get(key)
        for key in ("mean_alpha_live", "mean_alpha_init"):
            training[key] = aux_diag.get(key)
    return training


def _trace_margins(trace, gold: Tensor) -> Tensor:
    """Compare final live leaves only when both were scored in the same slate."""
    valid = trace.valid[:, _LIVE] & (trace.kind[:, _LIVE] == Kind.LEAF)
    ids = trace.ids[:, _LIVE]
    scores = trace.scores[:, _LIVE].float()

    def leaf_score(page):
        mask = valid & (ids == page[:, None, None])
        return scores.masked_fill(~mask, -torch.inf).amax(-1)

    live = gold[:, _LIVE]
    correct = leaf_score(live)
    stale = leaf_score(_other_world(live))
    both = correct.isfinite() & stale.isfinite()
    return correct[both] - stale[both]


@torch.no_grad()
def _evaluate(model, batch, length, args, device, amp, frontend=None):
    model.eval()
    track_quotient = hasattr(model.topology, "reset_quotient_stats")
    hierarchical = args.frozen_frontend == "kvbind_hier"
    alpha_sums = dict(mean_alpha_live=0., mean_alpha_init=0.)
    if frontend is not None:
        frontend.eval()
    telemetry = TelemetryAccumulator()
    hits, fresh_hits, latencies = [], [], []
    switches, margins, cosines, baselines = [], [], [], []
    extract_sec = frontend_sec = 0.
    for offset in range(0, args.eval_pairs, args.batch_pairs):
        size = min(args.batch_pairs, args.eval_pairs - offset)
        start = _clock(device)
        public, meta = batch(args.eval_split, length, offset, size)
        extract_sec += _clock(device) - start
        if not offset:
            # Sample the first batch before either stream is normalized.
            h12, h0 = public.frozen.writer.chunk(2, -1)
            h12_rms = h12.float().square().mean().sqrt().item()
            h0_rms = h0.float().square().mean().sqrt().item()
            del h12, h0
        with _autocast(device, amp):
            if frontend is not None:
                start = _clock(device)
                if hierarchical:
                    r_query, pages, stats = frontend(public)
                else:
                    public = replace(public, frozen=frontend(public.frozen))
                frontend_sec += _clock(device) - start
            if hierarchical:
                route, inputs = model.forward_preencoded, (public, r_query, pages)
            else:
                route, inputs = model, (public,)
            if not offset:
                route(*inputs, return_trace=True)  # warm up this length
                if track_quotient:
                    model.topology.reset_quotient_stats()
            start = _clock(device)
            result = route(*inputs, return_trace=True)
            latencies.append(1000 * (_clock(device) - start))
            del inputs
        telemetry.update(result.telemetry)
        trace = result.route
        leaf = trace.valid & trace.chosen & (trace.kind == Kind.LEAF)
        selected = trace.ids.masked_fill(~leaf, -1).amax((-1, -2))
        hits.append((selected == meta["gold_pages"]).cpu())
        live = selected[:, _LIVE].cpu().view(size, 2)
        switches.append((live >= 0).all(1) & (live[:, 0] != live[:, 1]))
        margins.append(_trace_margins(trace, meta["gold_pages"]).cpu())
        if hierarchical:
            q_hat = stats["q_hat"]
            cosines.append(F.cosine_similarity(q_hat[:, _LIVE], q_hat[:, _CONTROL], dim=-1).cpu())
            for key in alpha_sums:
                alpha_sums[key] += size * stats[key].item()
            del stats, r_query, q_hat
        else:
            questions = model._frozen_features(public.frozen.questions)
            cosines.append(_question_cosine(questions, public.frozen.question_valid).cpu())
        # Redaction makes the public cache identical after a private rebind.
        # Check the routed page against the fresh codebook outside the model.
        pages = meta["payload_positions"] // model.cfg.page
        eligible = _live_eligible(public, model.cfg.page)[::2].cpu()
        baselines.append(eligible.gather(1, pages).sum(1).double().reciprocal())
        routed = live[:, :, None] == pages[:, None]
        matches = (meta["fresh_payloads"][:, None] == meta["fresh_answers"][:, :, None]).all(-1)
        fresh_hits.append((routed & matches).any(-1))
        del public, result

    hit = torch.cat(hits)
    final = hit[:, _LIVE].view(-1, 2)
    margin = torch.cat(margins)
    summary = compute_summary_metrics(telemetry)
    metrics = {key: summary[key] for key in (
        "joint_route_peak", "joint_remote_peak", "joint_local_peak", "max_width_envelope",
        "hop_rate", "early_stop_rate",
    )}
    if hierarchical:
        metrics.update({key: value / args.eval_pairs for key, value in alpha_sums.items()})
    if track_quotient:
        metrics.update(model.topology.quotient_override_stats())
    metrics.update(
        h12_rms_pre=h12_rms, h0_rms_pre=h0_rms,
        live_vs_unrel_q_cos=torch.cat(cosines).mean().item(),
        paired_route_acc=final.all(1).float().mean().item(),
        paired_switch_rate=torch.cat(switches).float().mean().item(),
        reaffirm_final_acc=final[:, 0].float().mean().item(),
        revise_final_acc=final[:, 1].float().mean().item(),
        correct_vs_stale_margin=margin.mean().item() if margin.numel() else None,
        uniform_record_baseline=torch.cat(baselines).mean().item(),
        unrelated_ctrl_acc=hit[:, _CONTROL].float().mean().item(),
        route_exact_acc=hit.float().mean().item(),
        copy_route_acc=hit[:, _COPY].float().mean().item(),
        fresh_page_hit_rate=torch.cat(fresh_hits).float().mean().item(),
        extract_sec=extract_sec, frontend_sec=frontend_sec, route_sec=sum(latencies) / 1000,
        mean_latency_ms=sum(latencies) / len(latencies),
        p95_latency_ms=sorted(latencies)[math.ceil(.95 * len(latencies)) - 1],
        archive_end=_archive_length(length, model.cfg, args.synthetic),
    )
    return metrics


def _checkpoint_dims(cfg: Config) -> dict:
    return dict(width=cfg.width, state_dim=cfg.state_dim, page=cfg.page,
                local_window=cfg.local_window, top_pages=cfg.top_pages)


def _r6_arm(arm, cfg, flags, device):
    if arm == "m4_hegel_eucl":
        flags.setdefault("euclidean_bridge", True)
        arm = "m4_hegel"
    return build_arm(arm, cfg, flags).to(device)


def _r6_frontend(model, name, input_dim, seed, device, grad_checkpoint=True):
    cfg = model.cfg
    if name == "legacy":
        return None
    if name == "kvbind16":
        return KVBind16Frontend(input_dim, cfg, seed).to(device)
    if name == "kvbind_hier":
        from .r6_kvbind_hier import KVBindHierEngine

        frontend = KVBindHierEngine(
            input_dim, d_state=cfg.state_dim, page=cfg.page, seed=seed,
            grad_checkpoint=grad_checkpoint,
        ).to(device)
        # Also sets non-parameter routing options that state_dict cannot restore.
        model.prepare_direct_frozen_space()
        return frontend
    raise ValueError(f"unknown R6 frozen_frontend {name!r}")


def load_r6_checkpoint(path: Path, device: torch.device | str):
    """Restore the evaluation modules and return their tensor-free metadata."""
    meta = torch.load(path, map_location="cpu", weights_only=True)
    try:
        cfg = Config(**meta["cfg"])
        if _checkpoint_dims(cfg) != meta["cfg"] or cfg.top_pages != 1:
            raise ValueError("invalid R6 checkpoint cfg")
        model = _r6_arm(meta["arm"], cfg, meta["ablation_flags"], device)
        frontend = _r6_frontend(model, meta["frozen_frontend"], meta["input_dim"],
                                meta["seed"], device)
        model.load_state_dict(meta.pop("model_state"))
        model.eval()
        state = meta.pop("frontend_state")
        if (frontend is None) != (state is None):
            raise ValueError("R6 checkpoint frontend_state does not match frozen_frontend")
        if frontend is not None:
            frontend.load_state_dict(state)
            frontend.eval()
    except (KeyError, RuntimeError, TypeError) as error:
        raise ValueError(f"invalid R6 checkpoint {path}: {error}") from error
    return model, frontend, cfg, meta


def _run(args):
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("--device cuda requested but CUDA is unavailable")
        torch.cuda.reset_peak_memory_stats(device)
    elif args.synthetic:
        torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cfg = Config(width=args.width, state_dim=args.state_dim, page=args.page,
                 local_window=args.local_window, top_pages=1)
    amp = _resolve_amp(device, args.amp)
    flags = dict(args.ablation_flags)
    if args.load_ckpt is not None:
        model, frontend, _, meta = load_r6_checkpoint(args.load_ckpt, device)
        expected = dict(arm=args.arm, frozen_frontend=args.frozen_frontend, cfg=_checkpoint_dims(cfg))
        for key, value in expected.items():
            if meta[key] != value:
                raise ValueError(f"R6 checkpoint {key} mismatch: got {meta[key]!r}, expected {value!r}")
        flags = meta["ablation_flags"]
    else:
        model = _r6_arm(args.arm, cfg, flags, device)
    if not args.synthetic:
        tokenizer, backbone = _load_qwen(args.model_path, device)
    input_dim = None
    if args.frozen_frontend != "legacy":
        input_dim = _SYNTHETIC_DIM if args.synthetic else backbone.get_input_embeddings().embedding_dim
    if args.load_ckpt is None:
        frontend = _r6_frontend(model, args.frozen_frontend, input_dim, args.seed, device,
                                args.grad_checkpoint)
    elif frontend is not None and meta["input_dim"] != input_dim:
        raise ValueError(f"R6 checkpoint input_dim mismatch: got {meta['input_dim']}, expected {input_dim}")

    def batch(split, length, offset, count):
        seed = random.Random(f"v3/r6/{split}/{args.seed}/{length}").getrandbits(63)
        if args.synthetic:
            return make_synthetic_r6_batch(batch_pairs=count, seq_len=length, cfg=cfg,
                                           seed=seed + offset, device=device)
        pairs = [_qwen_pair(tokenizer, length, cfg, split, seed, i)
                 for i in range(offset, offset + count)]
        return build_r6_public_batch(pairs, cfg, device=device, backbone=backbone)

    if args.load_ckpt is None:
        training = _train(model, batch, args, device, amp, frontend)
    else:
        training = dict(train_sec=0., last_loss=None, grad_norm=None)
    if args.save_ckpt is not None:
        def cpu_state(module):
            return {key: value.detach().cpu() for key, value in module.state_dict().items()}

        checkpoint = dict(
            arm=args.arm, seed=args.seed, ablation_flags=flags, cfg=_checkpoint_dims(cfg),
            frozen_frontend=args.frozen_frontend, input_dim=input_dim, model_state=cpu_state(model),
            frontend_state=None if frontend is None else cpu_state(frontend),
        )
        with _atomic_output(args.save_ckpt) as tmp:
            torch.save(checkpoint, tmp)
    if args.frozen_frontend == "kvbind_hier":
        training.update(lambda_sparse=args.lambda_sparse, grad_checkpoint=args.grad_checkpoint)
    start = _clock(device)
    results = {str(length): _evaluate(model, batch, length, args, device, amp, frontend)
               for length in args.eval_lens}
    if hasattr(model.topology, "set_quotient_off") and not flags.get("quotient_off"):
        try:
            model.topology.set_quotient_off(True)
            for length in args.eval_lens:
                replay = _evaluate(model, batch, length, args, device, amp, frontend)
                metrics = results[str(length)]
                accuracy = replay["paired_route_acc"]
                metrics.update(quotient_off_paired_route_acc=accuracy,
                               quotient_drop=metrics["paired_route_acc"] - accuracy)
        finally:
            model.topology.set_quotient_off(False)
    params = sum(p.numel() for p in model.parameters())
    if frontend is not None:
        params += sum(p.numel() for p in frontend.parameters())
    return dict(
        arm=args.arm, mode="synthetic" if args.synthetic else "qwen", seed=args.seed,
        steps=args.steps, train_len=args.train_len, eval_lens=args.eval_lens, eval_split=args.eval_split,
        frozen_frontend=args.frozen_frontend, curriculum=args.curriculum,
        warmup_steps=args.warmup_steps, route_warmup_steps=args.route_warmup_steps,
        ablation_flags=flags if args.load_ckpt is not None else args.ablation_flags,
        grad_clip=args.grad_clip, weight_decay=args.weight_decay,
        lambda_final_ce=args.lambda_final_ce, lambda_pair=args.lambda_pair, lambda_qdiv=args.lambda_qdiv,
        **training, eval_sec=_clock(device) - start, eval_results=results,
        peak_vram_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        param_count=params, device=str(device), amp=amp,
        width=cfg.width, state_dim=cfg.state_dim, page=cfg.page, local_window=cfg.local_window,
        top_pages=cfg.top_pages, batch_pairs=args.batch_pairs, eval_pairs=args.eval_pairs, lr=args.lr,
        latency_scope="warmed executor forward per batch on cached features, including trace",
    )


def _curriculum(value: str) -> list[tuple[int, int]]:
    try:
        stages = []
        for stage in value.split(","):
            steps, length = map(int, stage.split(":"))
            if min(steps, length) < 1:
                raise ValueError
            stages.append((steps, length))
        return stages
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected positive steps:seq_len pairs, e.g. 100:2048,300:4096") from error


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=(*ARMS, "m4_hegel_eucl"), default="b0_flat")
    parser.add_argument("--model-path", type=Path, help="Local Qwen2.5-1.5B-Instruct directory")
    parser.add_argument("--synthetic", action="store_true", help="Use deterministic mock caches")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, help="Updates (default 2 or sum of curriculum steps)")
    parser.add_argument("--batch-pairs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--frozen-frontend", choices=("legacy", "kvbind16", "kvbind_hier"), default="legacy")
    parser.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=False,
                        help="Checkpoint kvbind_hier memory writes during training (default disabled)")
    parser.add_argument("--curriculum", type=_curriculum, help="Comma-separated steps:seq_len stages")
    parser.add_argument("--warmup-steps", type=int, default=0,
                        help="Linear warmup then cosine decay to 10%% of peak LR (0 disables both)")
    parser.add_argument("--route-warmup-steps", type=int, default=0,
                        help="For kvbind_hier, train frontend aux loss alone before enabling route loss")
    parser.add_argument("--ablation-flags", type=json.loads, default="{}",
                        help="JSON object of plugin ablation kwargs passed to build_arm")
    parser.add_argument("--grad-clip", type=float, default=0., help="Max gradient norm (0 disables)")
    parser.add_argument("--weight-decay", type=float, default=0.)
    parser.add_argument("--lambda-final-ce", type=float, default=0.)
    parser.add_argument("--lambda-pair", type=float, default=0.)
    parser.add_argument("--lambda-qdiv", type=float, default=0.)
    parser.add_argument("--lambda-sparse", type=float, default=0.,
                        help="Ramp the kvbind_hier write gate penalty to this weight (e.g. 0.05)")
    parser.add_argument("--train-len", type=int, default=4096)
    parser.add_argument("--eval-lens", type=int, nargs="+", default=[4096, 16384])
    parser.add_argument("--eval-pairs", type=int, default=2)
    parser.add_argument("--eval-split", choices=("dev", "test"), default="dev")
    parser.add_argument("--save-ckpt", type=Path, help="Atomically save CPU weights before evaluation")
    parser.add_argument("--load-ckpt", type=Path, help="Evaluate saved weights (requires --steps 0)")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--state-dim", type=int, default=32)
    parser.add_argument("--page", type=int, default=64)
    parser.add_argument("--local-window", type=int, default=512)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("auto", "none", "bf16", "fp16"),
                        nargs="?", const="auto", default="auto")
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args(argv)
    if args.steps is None:
        args.steps = sum(count for count, _ in args.curriculum) if args.curriculum else 2
    if args.load_ckpt is not None and args.steps != 0:
        parser.error("--load-ckpt requires --steps 0 for evaluation only")
    if args.curriculum is None:
        args.curriculum = [(args.steps, args.train_len)]
    elif sum(count for count, _ in args.curriculum) != args.steps:
        parser.error("--curriculum step counts must sum to --steps")
    weights = (args.lambda_final_ce, args.lambda_pair, args.lambda_qdiv, args.lambda_sparse)
    if args.warmup_steps < 0 or any(not math.isfinite(x) or x < 0
                                    for x in (args.grad_clip, args.weight_decay, *weights)):
        parser.error("warmup, clipping, weight decay and loss weights must be finite and nonnegative")
    if not isinstance(args.ablation_flags, dict):
        parser.error("--ablation-flags must be a JSON object")
    if args.route_warmup_steps < 0:
        parser.error("--route-warmup-steps must be nonnegative")
    if args.route_warmup_steps and args.frozen_frontend != "kvbind_hier":
        parser.error("--route-warmup-steps requires --frozen-frontend kvbind_hier")
    if args.route_warmup_steps and not (args.lambda_final_ce or args.lambda_pair):
        parser.error("--route-warmup-steps requires --lambda-final-ce or --lambda-pair")
    if args.lambda_sparse and args.frozen_frontend != "kvbind_hier":
        parser.error("--lambda-sparse requires --frozen-frontend kvbind_hier")
    if args.arm == "m4_hegel_eucl" and args.frozen_frontend != "kvbind_hier":
        parser.error("--arm m4_hegel_eucl requires --frozen-frontend kvbind_hier")
    if any(weights) and args.frozen_frontend not in ("kvbind16", "kvbind_hier"):
        parser.error("frontend losses require --frozen-frontend kvbind16 or kvbind_hier")
    if not args.synthetic:
        if args.model_path is None or not args.model_path.is_dir():
            parser.error(f"--model-path must be an existing local Qwen directory (got {args.model_path}). "
                         "Use --synthetic for offline runs.")
        if args.steps and any(length >= 16384 for _, length in args.curriculum):
            parser.error("R6 reserves 16K for evaluation")
    if (args.steps < 0 or min(args.batch_pairs, args.eval_pairs, args.train_len, *args.eval_lens) < 1
            or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("require nonnegative steps, positive lengths, pair counts and learning rate")
    try:
        report = _run(args)
        if args.output_json is not None:
            _write_json(args.output_json, report)
        else:
            print(json.dumps(report, indent=2, allow_nan=False))
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
