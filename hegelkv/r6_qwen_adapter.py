"""R6_FrozenQwenCanary. Train and measure v3 routing on frozen features.

Adjacent rows share an archive and independent questions. The first four
queries ask for the live binding at M_I, M_B, M_D and M_F. The next four
probe an unrelated binding at those cuts. The last asks for a snapshot of
the initial binding at M_F. Only the evaluator owns the two codebooks.

paired_route_acc requires both final live pages. unrelated_ctrl_acc scores
each world's final control, and route_exact_acc scores all nine top-1 page
decisions per world. A stop or fallback misses. Timings cover v3 execution
on cached features. The end-to-end train/eval totals include extraction.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Sequence

import torch
from torch import Tensor

from .bench_suite import Targets
from .interface import Config, FrozenStreams, Kind, PublicBatch
from .metrics import TelemetryAccumulator, compute_summary_metrics
from .train_eval import (
    ARMS, _autocast, _candidate_spans, _clock, _resolve_amp, _write_json,
    build_arm, compute_total_loss,
)

R6_CONFIG = Config(page=64, local_window=512, top_pages=1)
_LIVE, _CONTROL, _COPY = 3, 7, 8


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
    ).to(device).requires_grad_(False).eval()
    if len(model.layers) <= 12:
        raise ValueError("R6 needs a Qwen2 backbone with decoder layer 12")
    return tokenizer, model


def _encode(context: Tensor, lexical: Tensor, backbone, table: Tensor | None) -> Tensor:
    """Capture zero-based decoder block 12 and the separate lexical embedding."""
    if table is not None:
        # Fixed lookup + causal prefix context. A misplaced private token would
        # contaminate later features, just as with a contextual encoder.
        x = table[context]
        length = torch.arange(1, x.size(1) + 1, device=x.device)
        h12 = x + x.cumsum(1) / length[:, None]
        h0 = table[lexical]
    else:
        captured = []

        def capture(_layer, _args, output):
            captured.append(output[0] if isinstance(output, tuple) else output)

        hook = backbone.layers[12].register_forward_hook(capture)
        try:
            backbone(input_ids=context, use_cache=False, output_hidden_states=False)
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
        table = torch.randn(512, 16, generator=torch.Generator().manual_seed(625)).to(device)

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
    # M5 charges 0.1 per selected view in both budget dimensions, including
    # directory moves in the terminal slate. Leave room for a beam of these
    # charges. The executor independently caps physical reads at top_pages=1.
    budget = torch.tensor([1., float(cfg.page)], device=device) + 0.1 * cfg.beam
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


def _train(model, batch, args, device, amp):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=amp == "fp16")
    topology = type(model.topology).__module__.rsplit(".", 1)[-1]
    model.train()
    start = _clock(device)
    for step in range(args.steps):
        public, meta = batch("train", args.train_len, step * args.batch_pairs, args.batch_pairs)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            result = model(public, return_trace=True)
            spans = _candidate_spans(result.route, model.cfg, public, topology)
            loss = compute_total_loss(result, meta["targets"], model.cfg, lambda_route=1.,
                                      candidate_spans=spans)
        if not torch.isfinite(loss):
            raise ValueError(f"non-finite R6 loss at step {step + 1}")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        del public, result, loss
    return _clock(device) - start


@torch.no_grad()
def _evaluate(model, batch, length, args, device, amp):
    model.eval()
    telemetry = TelemetryAccumulator()
    hits, fresh_hits, latencies = [], [], []
    for offset in range(0, args.eval_pairs, args.batch_pairs):
        size = min(args.batch_pairs, args.eval_pairs - offset)
        public, meta = batch("dev", length, offset, size)
        with _autocast(device, amp):
            if not offset:
                model(public, return_trace=True)  # warm up this length
            start = _clock(device)
            result = model(public, return_trace=True)
            latencies.append(1000 * (_clock(device) - start))
        telemetry.update(result.telemetry)
        trace = result.route
        leaf = trace.valid & trace.chosen & (trace.kind == Kind.LEAF)
        selected = trace.ids.masked_fill(~leaf, -1).amax((-1, -2))
        hits.append((selected == meta["gold_pages"]).cpu())
        # Redaction makes the public cache identical after a private rebind.
        # Check the routed page against the fresh codebook outside the model.
        pages = meta["payload_positions"] // model.cfg.page
        routed = selected[:, _LIVE].cpu().view(size, 2, 1) == pages[:, None]
        matches = (meta["fresh_payloads"][:, None] == meta["fresh_answers"][:, :, None]).all(-1)
        fresh_hits.append((routed & matches).any(-1))
        del public, result

    hit = torch.cat(hits)
    summary = compute_summary_metrics(telemetry)
    metrics = {key: summary[key] for key in (
        "joint_route_peak", "joint_remote_peak", "joint_local_peak", "max_width_envelope",
        "hop_rate", "early_stop_rate",
    )}
    metrics.update(
        paired_route_acc=hit[:, _LIVE].view(-1, 2).all(1).float().mean().item(),
        unrelated_ctrl_acc=hit[:, _CONTROL].float().mean().item(),
        route_exact_acc=hit.float().mean().item(),
        copy_route_acc=hit[:, _COPY].float().mean().item(),
        fresh_page_hit_rate=torch.cat(fresh_hits).float().mean().item(),
        mean_latency_ms=sum(latencies) / len(latencies),
        p95_latency_ms=sorted(latencies)[math.ceil(.95 * len(latencies)) - 1],
        archive_end=_archive_length(length, model.cfg, args.synthetic),
    )
    return metrics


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
    model = build_arm(args.arm, cfg).to(device)
    if not args.synthetic:
        tokenizer, backbone = _load_qwen(args.model_path, device)

    def batch(split, length, offset, count):
        seed = random.Random(f"v3/r6/{split}/{args.seed}/{length}").getrandbits(63)
        if args.synthetic:
            return make_synthetic_r6_batch(batch_pairs=count, seq_len=length, cfg=cfg,
                                           seed=seed + offset, device=device)
        pairs = [_qwen_pair(tokenizer, length, cfg, split, seed, i)
                 for i in range(offset, offset + count)]
        return build_r6_public_batch(pairs, cfg, device=device, backbone=backbone)

    elapsed = _train(model, batch, args, device, amp)
    start = _clock(device)
    results = {str(length): _evaluate(model, batch, length, args, device, amp)
               for length in args.eval_lens}
    return dict(
        arm=args.arm, mode="synthetic" if args.synthetic else "qwen", seed=args.seed,
        steps=args.steps, train_len=args.train_len, eval_lens=args.eval_lens,
        train_sec=elapsed, eval_sec=_clock(device) - start, eval_results=results,
        peak_vram_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        param_count=sum(p.numel() for p in model.parameters()), device=str(device), amp=amp,
        width=cfg.width, state_dim=cfg.state_dim, page=cfg.page, local_window=cfg.local_window,
        top_pages=cfg.top_pages, batch_pairs=args.batch_pairs, eval_pairs=args.eval_pairs, lr=args.lr,
        latency_scope="warmed executor forward per batch on cached features, including trace",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, default="b0_flat")
    parser.add_argument("--model-path", type=Path, help="Local Qwen2.5-1.5B-Instruct directory")
    parser.add_argument("--synthetic", action="store_true", help="Use deterministic mock caches")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--batch-pairs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--train-len", type=int, default=4096)
    parser.add_argument("--eval-lens", type=int, nargs="+", default=[4096, 16384])
    parser.add_argument("--eval-pairs", type=int, default=2)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--state-dim", type=int, default=32)
    parser.add_argument("--page", type=int, default=64)
    parser.add_argument("--local-window", type=int, default=512)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("auto", "none", "bf16", "fp16"),
                        nargs="?", const="auto", default="auto")
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args(argv)
    if not args.synthetic:
        if args.model_path is None or not args.model_path.is_dir():
            parser.error(f"--model-path must be an existing local Qwen directory (got {args.model_path}). "
                         "Use --synthetic for offline runs.")
        if args.steps and args.train_len >= 16384:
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
