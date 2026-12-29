"""Option 2b pilot with frozen Qwen, an evicted reader and a causal NoPE writer.

Run with --model-path tiny --out-json /tmp/dual.json for an offline CPU smoke
test. A local Qwen2.5-1.5B-Instruct directory selects layer 12 and 4K training.
Only the training cache is sampled by the optimizer. Dev validation uses full
quartets and all reporting panels stay closed until every arm has been fitted.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from remapkv import core
from remapkv.regime2 import nope_router_runner as stage
from remapkv.regime2 import stage0a_benchmark as bench
from remapkv.regime2.nope_router import (
    NoPEPageRouter, _mlp, _rmsnorm, causal_key_latch, copy_shared_init,
    param_count_breakdown, shared_init_sha256,
)
from remapkv.regime2.rope_adapter import RopeAdapter
from remapkv.regime2.stage0a_runner import _ids, _load, _worlds


ARMS = ("a4_wy", "a4_innov", "a2_gdn", "query_blind", "c0_static")
MODES = ("dual_frozen_ortho", "dual_trainable_ortho", "h12_only")


class DualStreamNoPERouter(NoPEPageRouter):
    """Dual inputs pack [control, identity] along the last axis for writer and query.

    Archive inputs have just one stream, h0 in dual mode and h12 otherwise.
    The frozen backbone is external to the router, optimizer and checkpoints.
    """

    def __init__(self, hidden, d_state=64, arm="a4_wy", *, stream_mode=MODES[0],
                 mlp_qpool=False, residuals=False, key_latch=True, **kwargs):
        if arm not in ARMS or stream_mode not in MODES:
            raise ValueError("unknown pilot arm or stream mode")
        dual = stream_mode != "h12_only"
        if dual and (not key_latch or d_state > hidden):
            raise ValueError("dual mode requires the latch and d_state <= hidden")
        if residuals and stream_mode != "dual_trainable_ortho":
            raise ValueError("--residuals is specific to dual_trainable_ortho")
        # Stage B initializes both tied projections orthogonally and the last
        # layer of each residual to zero. Keep its RNG draws for all arms.
        super().__init__(hidden, d_state, arm, key_latch=key_latch, **kwargs)
        self.stream_mode = stream_mode
        self.dual = dual
        self.residuals = residuals
        if dual or mlp_qpool:
            self.q_pool = _mlp(hidden, 64, 1)
        if dual:
            trainable = stream_mode == "dual_trainable_ortho"
            self.W_ent.requires_grad_(trainable)
            self.W_addr.requires_grad_(trainable)
            if not residuals:
                self.k_res = self.v_res = self.q_res = None

    def ortho_loss(self):
        if self.stream_mode != "dual_trainable_ortho":
            return self.log_scale.new_zeros(())
        eye = torch.eye(self.d_state, device=self.log_scale.device, dtype=self.log_scale.dtype)
        return sum((w @ w.mT - eye).square().sum()
                   for w in (self.W_ent.weight, self.W_addr.weight)) / (2 * self.d_state)

    def _streams(self, packed):
        h12, h0 = packed.split(self.W_ent.in_features, -1)
        dtype = self.W_ent.weight.dtype
        return _rmsnorm(h12.to(dtype)), _rmsnorm(h0.to(dtype))

    def _scan(self, writer_hidden, cut_positions):
        if not self.dual or self.arm == "c0_static":
            return super()._scan(writer_hidden, cut_positions)
        batch, length, _ = writer_hidden.shape
        boundaries = set(cut_positions.values())
        if any(not isinstance(t, int) or not 0 <= t <= length for t in boundaries):
            raise ValueError("cuts must be integer prefix lengths within the writer sequence")
        h, identity = self._streams(writer_hidden)
        e_raw = self.W_ent(identity)
        v_raw = self.W_addr(identity)
        if self.residuals:
            e_raw = e_raw + .1 * self.k_res(h)
            v_raw = v_raw + .1 * self.v_res(h)
        lam = (self.latch_net(h).squeeze(-1) + self.latch_bias).sigmoid()
        trace, _ = causal_key_latch(e_raw, lam)
        keys, valid_k = core.signed_norm(trace)
        values, valid_v = core.signed_norm(v_raw)
        valid = valid_k & valid_v
        logits = self.gate_net(h).squeeze(-1) + self.gate_bias
        decay = None
        if self.arm == "a2_gdn":
            decay = (self.decay_net(h).squeeze(-1) + self.decay_bias).sigmoid()

        # The inherited chunk kernel owns admission statistics, exact_gdn_chunk_wy,
        # core.mode_w_chunk_wy and the projection bound for every arm.
        def advance(m, g, start, end):
            args = (m, g, keys[:, start:end], values[:, start:end], logits[:, start:end],
                    valid[:, start:end], None if decay is None else decay[:, start:end])
            if self.training and torch.is_grad_enabled() and length > self.chunk_size:
                return checkpoint(self._write_chunk, *args, use_reentrant=False)
            return self._write_chunk(*args)

        M = h.new_zeros((batch, self.d_state, self.d_state))
        G = torch.zeros_like(M)
        snapshots, gates = {0: M}, []
        for start in range(0, length, self.chunk_size):
            end = min(length, start + self.chunk_size)
            for t in boundaries:
                if start < t < end:
                    # Probes never split the continuing recurrence.
                    snapshots[t] = advance(M, G, start, t)[0]
            M, G, alpha = advance(M, G, start, end)
            gates.append(alpha)
            if end in boundaries:
                snapshots[end] = M
        return M, torch.cat(gates, -1) if gates else logits, {
            name: snapshots[t] for name, t in cut_positions.items()
        }, lam

    def _read(self, q_h12, M, zero_state):
        if not self.dual or self.arm == "query_blind":
            # The Stage B blind branch reads only its normalized q_const.
            return super()._read(q_h12, M, zero_state)
        h, identity = self._streams(q_h12)
        weights = self.q_pool(h).softmax(-2)
        query = self.W_ent((weights * identity).sum(-2))
        if self.residuals:
            query = query + .1 * self.q_res((weights * h).sum(-2))
        q_hat = core.signed_norm(query)[0]
        if self.arm == "c0_static":
            return self.static_q(q_hat)
        if zero_state:
            return torch.zeros_like(M[..., 0, :])
        return (M @ q_hat.unsqueeze(-1)).squeeze(-1)


def _writer_ids(tok, doc, worlds):
    """Redact before embedding and scan all four-token windows, including page joins."""
    positions = doc.payload_positions
    forbidden = {worlds[0].prefix_ids[p:p + 4] for p in positions}
    # Stage B reserves 0000 for h12. Use four individual X tokens here, even
    # when the tokenizer would merge XXXX into a single token.
    mask = bench._encode(tok, "X") * 4
    if (len(mask) != 4 or tok.decode(mask) != "XXXX" or mask in forbidden
            or len(forbidden) != len(positions) or not positions):
        raise AssertionError("invalid writer redaction mask or archive codebook")
    rows = []
    for world in worlds:
        ids = list(world.prefix_ids)
        for p in positions:
            if world.prefix_ids[p:p + 4] != worlds[0].prefix_ids[p:p + 4]:
                raise AssertionError("archive payload changed across interventions")
            ids[p:p + 4] = mask
        ids = tuple(ids)
        if (any(ids[p:p + 4] != mask for p in positions)
                or not forbidden.isdisjoint(zip(ids, ids[1:], ids[2:], ids[3:]))):
            raise AssertionError("an archive payload entered the identity writer")
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.int32)


def _archive_ids(tok, doc, stop):
    """Reproduce the exact neutral host IDs for addresses, including rebinds."""
    if isinstance(doc, bench.Pair):
        neutral = bench.make_neutral_directive_pair(doc, tok)
        common = neutral.control_doc.prefix_ids
        if common != neutral.revision_doc.prefix_ids:
            raise AssertionError("neutral archive differed between worlds")
    else:
        size = doc.page_size
        _, filler = bench._fill(tok, size, random.Random("v5.2/neutral"))
        common = list(doc.worlds[0].prefix_ids)
        for p in doc.directive_pages:
            common[p * size:(p + 1) * size] = filler
    return torch.tensor([common[:stop]], dtype=torch.int32)


@dataclass
class Item:
    # Store just one complete writer. Stage B verifies the common future
    # byte-for-byte, so only the excluded pages need additional hidden states.
    writer_h12: Tensor
    page_h12: tuple[Tensor, ...]
    archive_h12: Tensor
    question_h12: tuple[Tensor, ...]
    writer_ids: Tensor
    archive_ids: Tensor
    question_ids: tuple[Tensor, ...]
    excluded_pages: tuple[int, ...]
    gold_pages: tuple[tuple[int, ...], ...]  # [world][query]

    @torch.no_grad()
    def inputs(self, backbone, dual):
        device = backbone.device
        writer = self.writer_h12.to(device).expand(self.writer_ids.size(0), -1, -1).clone()
        for page, patch in zip(self.excluded_pages, self.page_h12, strict=True):
            size = patch.size(1)
            writer[1:, page * size:(page + 1) * size] = patch.to(device)
        questions = tuple(q.to(device) for q in self.question_h12)
        if not dual:
            return writer, self.archive_h12.to(device), questions
        embed = backbone.get_input_embeddings()
        writer = torch.cat((writer, embed(self.writer_ids.to(device))), -1)
        questions = tuple(torch.cat((q, embed(ids.to(device))), -1)
                          for q, ids in zip(questions, self.question_ids, strict=True))
        return writer, embed(self.archive_ids.to(device)), questions


@torch.no_grad()
def _prefill(reader, tok, doc, *, cache=False, train=False):
    """Prepare both streams from the same worlds. Never retain KV in the CPU cache."""
    size = reader.page_size
    device = reader.backbone.device

    def store(t):
        # Copy even CPU views so slices cannot pin whole histories or quartets.
        return t.to("cpu", dtype=torch.bfloat16, copy=True) if cache else t

    if isinstance(doc, bench.Pair):
        # _features calls reader.prefill_evicted_pair and prefills both questions
        # independently after checking the matched pair and neutral host.
        host, feat = stage._features(reader, tok, doc, cpu=False)
        worlds = _worlds(doc)
        qids = (worlds[0].question_ids, worlds[0].unrelated_question_ids)
        questions = feat.questions
        excluded = (feat.directive,)
        base, patches = feat.left, (store(feat.right_page),)
        gold = tuple((g, feat.unrelated) for g in feat.gold)
    else:
        host, writers = stage._prefill_crossed(reader, tok, doc)
        indices = (0, 3) if train else (0, 1, 2, 3)
        worlds = tuple(doc.worlds[i] for i in indices)
        qids = worlds[0].question_ids
        questions = tuple(reader.prefill(_ids(q, device)).writer_hidden for q in qids)
        excluded = doc.directive_pages
        base = writers[:1]
        patches = tuple(store(writers[list(indices[1:]), p * size:(p + 1) * size]) for p in excluded)
        gold = tuple(w.gold_pages for w in worlds)
        if (any(gold[0][j] == gold[-1][j] for j in (0, 1))
                or len({g[2] for g in gold}) != 1 or len(doc.payload_positions) != 9):
            raise AssertionError("crossed interventions must flip both targets and preserve E2")

    stop = size * stage._remote(reader, base.size(1))
    writer_ids = _writer_ids(tok, doc, worlds)
    archive_ids = _archive_ids(tok, doc, stop)
    for p in excluded:
        span = slice(p * size, (p + 1) * size)
        if (archive_ids[:, span] == writer_ids[:, span]).all(-1).any():
            raise AssertionError("a directive page entered the identity archive")
    if any(len(set(g)) != len(qids) or set(g).intersection((0, *excluded)) for g in gold):
        raise AssertionError("invalid or overlapping gold pages")
    return host, Item(store(base), patches, store(host.writer_hidden[:, :stop]),
                      tuple(map(store, questions)), writer_ids, archive_ids,
                      tuple(torch.tensor([q], dtype=torch.int32) for q in qids), excluded, gold)


def _cache(args, reader, tok, seeds, *, train):
    split, namespace = ("train", "cache") if train else ("dev", "validation")
    data_seed = random.Random(seeds[namespace]).getrandbits(63)
    if train:
        pairs = {"exchangeable": args.n_cache, "mixed": args.n_cache // 2, "crossed": 0}[args.train_mix]
        crossed = args.n_cache - pairs
    else:
        pairs, crossed = args.val_pairs, args.val_crossed
    data, manifest, seen = [], [], set()
    for make, count in ((stage.make_exchangeable_pair, pairs), (stage.make_crossed_quartet, crossed)):
        for i in range(count):
            doc = make(tok, args.seq_len, split, data_seed, index=i, page_size=reader.page_size,
                       local_window=reader.local_window)
            host, item = _prefill(reader, tok, doc, cache=True, train=train)
            del host
            if isinstance(doc, bench.Pair):
                # Preserve Stage B's exact exchangeable manifest and hash.
                c, r = _worlds(doc)
                identity = stage._sha([c.prefix_ids, r.prefix_ids])
                entry = dict(index=i, prefix_sha256=identity, split=split,
                             gold_pages=(c.gold_page, r.gold_page, c.unrelated_gold_page),
                             directive=c.directive_page, entity_ids=[bench._encode(tok, " " + name)
                                                                     for name in (c.entity, c.unrelated_entity)])
            else:
                indices = (0, 3) if train else (0, 1, 2, 3)
                identity = stage._sha([doc.worlds[j].prefix_ids for j in indices])
                entry = dict(index=i, prefix_sha256=identity, split=split, world_indices=indices,
                             gold_pages=item.gold_pages, directive_pages=item.excluded_pages,
                             entity_ids=[bench._encode(tok, " " + name) for name in doc.worlds[0].entities])
            if identity in seen:
                raise AssertionError("duplicate cache document")
            seen.add(identity)
            manifest.append(entry)
            data.append(item)
    return data, stage._sha(manifest), dict(split=split, seed=data_seed, exchangeable=pairs, crossed=crossed)


def _score(router, reader, inputs, excluded):
    writer, archive, questions = inputs
    size = reader.page_size
    states, alphas = router.build_state(writer)
    addr = router.encode_archive_addresses(archive)
    scores = [router.score_pages(q, states, addr, size, addr.size(1) // size, excluded)
              for q in questions]
    return torch.stack(scores, dim=1), alphas


def _forward(router, reader, item):
    inputs = item.inputs(reader.backbone, router.dual)
    logits, alphas = _score(router, reader, inputs, item.excluded_pages)
    gold = logits.new_tensor(item.gold_pages, dtype=torch.long)
    # Average over worlds first so the two- and three-query documents each
    # contribute one unit of weight when we take the mean across queries.
    query_ce = torch.stack([F.cross_entropy(logits[:, j], gold[:, j]) for j in range(gold.size(1))])
    return query_ce, alphas, logits, gold


@torch.no_grad()
def _validate(router, reader, val):
    router.eval()
    pairs, crossed, losses = [], [], []
    for item in val:
        query_ce, _, logits, gold = _forward(router, reader, item)
        losses.append(query_ce.mean())
        hit = logits.argmax(-1).eq(gold)
        if hit.size(1) == 2:
            pairs.append(torch.stack((*query_ce, hit[:, 0].all(), hit[0, 1], hit[1, 1], hit.all())))
        else:
            crossed.append(torch.stack((query_ce.mean(), hit[:, :2].all(), hit.all())))
    ce_t, ce_u, paired, ctrl, rev, joint = torch.stack(pairs).double().mean(0).tolist()
    ce_x, both, all3 = torch.stack(crossed).double().mean(0).tolist()
    return dict(val_ce=torch.stack(losses).double().mean().item(),
                val_target_ce=ce_t, val_unrelated_ce=ce_u, val_crossed_ce=ce_x,
                val_target_paired=paired, val_unrelated_ctrl=ctrl, val_unrelated_rev=rev,
                val_unrelated=.5 * (ctrl + rev), val_joint4=joint,
                val_crossed_both=both, val_crossed_all3=all3)


def _optimizer(args, router):
    params = [p for p in router.parameters() if p.requires_grad]
    if router.stream_mode == "dual_trainable_ortho":
        projections = [router.W_ent.weight, router.W_addr.weight]
        proj_ids = {id(p) for p in projections}
        params = [dict(params=[p for p in params if id(p) not in proj_ids]),
                  dict(params=projections, lr=.2 * args.lr)]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    # Multiply both groups by the same cosine factor down to 10% of their
    # respective initial rates, preserving the 1:5 ratio at every update.
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: .1 + .45 * (1. + math.cos(math.pi * step / max(args.steps, 1))))
    return opt, sched


def _train(args, router, reader, cache, val, seed):
    opt, sched = _optimizer(args, router)
    order = stage.epoch_indices(len(cache), seed)
    usage = [0] * len(cache)
    recent = deque(maxlen=100)
    draws, history, checks = [], [], []
    best_score = best = best_weights = None
    for step in range(1 if args.steps else 0, args.steps + 1):
        if step:
            router.train()
            opt.zero_grad(set_to_none=True)
            sparse = args.lambda_sparse * min(1., step / max(1, args.sparse_warmup_steps))
            if router.arm == "c0_static":
                sparse = 0.
            totals = router.log_scale.new_zeros(2)
            n_crossed = 0
            for _ in range(args.batch_size):
                i = next(order)
                usage[i] += 1
                draws.append((step, i))
                item = cache[i]
                query_ce, alphas, _, _ = _forward(router, reader, item)
                ce = query_ce.mean()
                n_crossed += int(len(item.excluded_pages) == 2)
                alpha = alphas.mean()
                ((ce + sparse * alpha) / args.batch_size).backward()
                totals += torch.stack((ce.detach(), alpha.detach())) / args.batch_size
            # One parameter-only penalty per optimizer step, including controls.
            ortho = args.lambda_ortho * router.ortho_loss()
            if ortho.requires_grad:
                ortho.backward()
            norm = nn.utils.clip_grad_norm_(router.parameters(), 1., error_if_nonfinite=True)
            lr = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            step_ce, alpha_mean = totals.tolist()
            recent.append(step_ce)
            history.append(dict(step=step, ce=step_ce, ma100_ce=statistics.fmean(recent),
                                n_crossed=n_crossed, lambda_sparse=sparse, mean_alpha=alpha_mean,
                                ortho_loss=ortho.item(), grad_norm=norm.item(), lr=lr))
        if step % 250 == 0 or step == args.steps:
            result = dict(step=step, **_validate(router, reader, val), sha256=stage._weights_sha(router))
            checks.append(result)
            score = (result["val_crossed_all3"] + result["val_joint4"], -result["val_ce"])
            if best_score is None or score > best_score:
                best_score, best = score, result
                best_weights = {k: v.detach().cpu().clone() for k, v in router.state_dict().items()}
            print(f"{router.arm:12} step {step:4d}  " + "  ".join(
                f"{k}={result[k]:.4f}" for k in ("val_ce", "val_target_paired", "val_unrelated",
                                                 "val_joint4", "val_crossed_both", "val_crossed_all3")),
                  flush=True)
    distinct = sum(n > 0 for n in usage)
    if max(usage) - min(usage) > 1 or distinct != min(len(cache), args.steps * args.batch_size):
        raise AssertionError("cache epoch violated without-replacement sampling")
    # Keep the original Stage B joint4-only diagnostic separate from the
    # combined selector that actually determines the best evaluation weights.
    best_joint4 = max(checks, key=lambda r: (r["val_joint4"], -r["val_ce"]))
    return dict(cache_usage_min=min(usage), cache_usage_max=max(usage), cache_distinct_count=distinct,
                presentation_order_sha256=stage._sha(draws), cache_usage_distinct_count=distinct,
                ma100_ce=statistics.fmean(recent) if recent else None, train=history, validation=checks,
                final=checks[-1], best=best, best_val_joint4=best_joint4,
                gradients_finite=all(math.isfinite(x["grad_norm"]) for x in history)), best_weights


def _fit_arms(args, reader, tok, report, seeds):
    cache, report["cache_sha256"], report["cache"] = _cache(args, reader, tok, seeds, train=True)
    val, report["validation_sha256"], report["validation_cache"] = _cache(
        args, reader, tok, seeds, train=False)
    hp = {k: getattr(args, k) for k in ("d_state", "chunk_size", "init_bias", "gdn_decay_bias",
                                        "normalize_read", "score_mode", "stream_mode", "residuals",
                                        "key_latch", "mlp_qpool")}
    hidden = reader.backbone.config.hidden_size
    device = reader.backbone.device
    torch.manual_seed(seeds["master_init"])
    master = DualStreamNoPERouter(hidden, **hp)
    report["shared_init_sha256"] = shared_init_sha256(master)
    routers = {}
    for arm in args.arms:
        torch.manual_seed(stage.namespace_seed(seeds["master_init"], arm))
        router = DualStreamNoPERouter(hidden, arm=arm, **hp)
        copy_shared_init(master, router)
        sha = shared_init_sha256(router)
        if sha != report["shared_init_sha256"]:
            raise AssertionError("shared initialization drifted")
        router.to(device)
        start = stage._clock(device)
        record, best_weights = _train(args, router, reader, cache, val, seeds["train_order"])
        record.update(train_sec=stage._clock(device) - start, shared_init_sha256=sha,
                      param_count=param_count_breakdown(router),
                      trainable_params=sum(p.numel() for p in router.parameters() if p.requires_grad))
        if router.stream_mode == "dual_frozen_ortho":
            for projection in ("W_ent", "W_addr"):
                w = getattr(router, projection).weight
                if w.requires_grad or not torch.equal(w.cpu(), getattr(master, projection).weight):
                    raise AssertionError("frozen identity projection drifted")
        order_sha = record["presentation_order_sha256"]
        if report.setdefault("presentation_order_sha256", order_sha) != order_sha:
            raise AssertionError("training presentation order differed between arms")
        report["arms"][arm] = record
        routers[arm, "final"] = router.eval()
        record["best_eval_checkpoint"] = "final"
        if record["best"]["step"] != args.steps:
            best = DualStreamNoPERouter(hidden, arm=arm, **hp)
            best.load_state_dict(best_weights)
            routers[arm, "best"] = best.to(device).eval()
            record["best_eval_checkpoint"] = "best"
    return routers


def _pair_forensics(row):
    # The unrelated query at the initial cut has seen neither intervention.
    # Count one prediction per pair, exactly as in analyze_stageB_forensics.
    cell = bench._design_cell(row["split"], row["seed"], row["seq_len"], row["index"])
    first, second = row["gold_pages"][0], row["unrelated_gold_page"]
    if not cell.init_first:
        first, second = second, first
    pred = row["p_U_cuts"]["M_I"][0]
    same = [a == b for a, b in zip(row["p_nat"], row["p_unrel"], strict=True)]
    row["init_target_first"] = bool(cell.init_first)
    row["metrics"].update(M_I_A_second=float(pred == second), M_I_A_first=float(pred == first),
                          p_nat_eq_p_unrel_w0=float(same[0]), p_nat_eq_p_unrel_w1=float(same[1]),
                          p_nat_eq_p_unrel_rate=statistics.fmean(same))
    if row["arm"] == "query_blind" and not all(same):
        raise AssertionError("constant-query control used entity information")
    if row["arm"] == "c0_static" and any(row["metrics"][k + "_genuine_donor_redirect"]
                                         for k in ("route", "frozen_gen", "copy_gen")):
        raise AssertionError("static control produced a donor redirect")


@torch.no_grad()
def _evaluate(args, reader, copy, tok, routers, seeds, length, count, examples):
    """Use the original Stage B routing interventions, generators and aggregations."""
    seed = random.Random(seeds["eval_16k" if length == 16384 else "eval_4k"]).getrandbits(63)
    rebind = random.Random(stage.namespace_seed(seeds["rebind"], length))
    manifest = stage.build_manifests(tok)[args.split]
    panels = {key: [] for key in routers}
    elapsed = Counter()
    size, device = reader.page_size, reader.backbone.device
    dual = args.stream_mode != "h12_only"
    for i in range(count):
        pair = stage._pair(args, reader, tok, length, args.split, seed, i)
        fresh_seed = rebind.getrandbits(63)
        fresh = bench.rebind_archive_payloads(pair, tok, fresh_seed)
        c, r = _worlds(pair)
        host, item = _prefill(reader, tok, pair)
        new_host = stage._neutral_host(reader, tok, fresh)
        writer, archive, questions = item.inputs(reader.backbone, dual)
        start = c.directive_page * size
        feat = stage._Features(archive, writer[:1], writer[1:, start:start + size],
                               questions, c.directive_page, (c.gold_page, r.gold_page),
                               c.unrelated_gold_page)
        # _route_pair reads only the address features from this view. Both
        # decoders always use the untouched real host, including on rebind.
        fresh_features = new_host
        if dual:
            ids = _archive_ids(tok, fresh, archive.size(1))
            fresh_features = replace(new_host, writer_hidden=reader.backbone.get_input_embeddings()(ids.to(device)))

        @lru_cache(maxsize=None)
        def decode(endpoint, intervention, question, page):
            # Swap has a separate cache key so prediction exchange is tested.
            return stage._decode(reader if endpoint == "frozen" else copy,
                                 new_host if intervention == "fresh" else host,
                                 question, page, item.excluded_pages)

        with stage._audit(host) as original_sha, stage._audit(new_host) as rebound_sha:
            if original_sha == rebound_sha:
                raise AssertionError("fresh payloads did not change the decoder cache")
            for key, router in routers.items():
                t0 = stage._clock(device)
                arm, checkpoint_name = key
                row = dict(kind="pair", protocol=args.protocol, arm=arm, checkpoint=checkpoint_name,
                           index=i, seq_len=length, split=pair.split, seed=seed, rebind_seed=fresh_seed,
                           entities=(c.entity, c.unrelated_entity), gold_pages=feat.gold,
                           unrelated_gold_page=feat.unrelated, excluded_pages=item.excluded_pages,
                           answers=(c.answer, r.answer), answer_ids=(c.answer_ids, r.answer_ids),
                           unrelated_answer=c.unrelated_answer, unrelated_answer_ids=c.unrelated_answer_ids,
                           fresh_answers=[w.answer for w in _worlds(fresh)],
                           fresh_answer_ids=[w.answer_ids for w in _worlds(fresh)],
                           prefix_sha256=original_sha, fresh_prefix_sha256=rebound_sha,
                           **stage._route_pair(router, feat, pair, fresh_features, manifest))
                for endpoint in ("frozen", "copy"):
                    stage._generate_pair(row, pair, fresh, tok, decode, endpoint,
                                         endpoint == "copy" and args.reader_mode == "prompt")
                _pair_forensics(row)
                panels[key].append(row)
                examples.append(row)
                elapsed[key] += stage._clock(device) - t0
        decode.cache_clear()
        del host, new_host, item, fresh_features, feat, writer, archive, questions
    return {key: dict(stage._summarize(rows), protocol=args.protocol, eval_sec=elapsed[key])
            for key, rows in panels.items()}


def _crossed_summary(rows):
    result = stage._means([row["metrics"] for row in rows])
    result["n_world_queries"] = 4 * len(rows)
    for name in ("p0_eq_p1", "p0_eq_p1_eq_p2"):
        result[name + "_count"] = round(result[name + "_rate"] * result["n_world_queries"])
    for position in ("last", "first"):
        combined = []
        for j in (0, 1):
            values = [row["metrics"][f"crossed_p{j}_paired"] for row in rows
                      if (row["excluded_pages"][j] > row["excluded_pages"][1-j]) == (position == "last")]
            combined.extend(values)
            result[f"p{j}_paired_when_{position}"] = statistics.fmean(values) if values else None
            result[f"p{j}_{position}_n_quartets"] = len(values)
        result[f"combined_paired_when_{position}"] = statistics.fmean(combined)
    return result


@torch.no_grad()
def _crossed(args, reader, copy, tok, routers, namespace_seed, length, count, examples):
    seed = random.Random(namespace_seed).getrandbits(63)
    panels = {key: [] for key in routers}
    elapsed = Counter()
    device = reader.backbone.device
    for i in range(count):
        doc = stage.make_crossed_quartet(tok, length, args.split, seed, i,
                                         page_size=reader.page_size, local_window=reader.local_window)
        host, item = _prefill(reader, tok, doc)
        inputs = item.inputs(reader.backbone, args.stream_mode != "h12_only")
        base = doc.worlds[0]
        answers = [[bench._encode(tok, a) for a in w.answers] for w in doc.worlds]

        @lru_cache(maxsize=None)
        def decode(endpoint, j, page):
            ids = base.question_ids[j]
            if endpoint == "copy" and args.reader_mode == "prompt":
                ids = stage._with_instruction(tok, base.entities[j], tok.decode(ids))
            return stage._decode(reader if endpoint == "frozen" else copy, host, ids, page, item.excluded_pages)

        with stage._audit(host) as digest:
            for key, router in routers.items():
                t0 = stage._clock(device)
                arm, checkpoint_name = key
                logits, _ = _score(router, reader, inputs, item.excluded_pages)
                pages = logits.argmax(-1).tolist()
                hits = [[p == g for p, g in zip(pred, want, strict=True)]
                        for pred, want in zip(pages, item.gold_pages, strict=True)]
                metrics = stage._crossed_metrics(hits)
                metrics.update(p0_eq_p1_rate=statistics.fmean(a == b for a, b, _ in pages),
                               p0_eq_p1_eq_p2_rate=statistics.fmean(a == b == c for a, b, c in pages))
                if arm == "query_blind" and (metrics["crossed_both_targets_quartet"]
                                             or metrics["p0_eq_p1_eq_p2_rate"] != 1.):
                    raise AssertionError("constant-query control used entity information")
                generations = {}
                for endpoint in ("frozen", "copy"):
                    gen = [[decode(endpoint, j, p) for j, p in enumerate(pred)] for pred in pages]
                    generations[endpoint] = gen
                    hits = [[p == g for p, g in zip(pred, want, strict=True)]
                            for pred, want in zip(gen, answers, strict=True)]
                    metrics.update({f"{endpoint}_gen_{k}": v for k, v in stage._crossed_metrics(hits).items()})
                row = dict(kind="crossed", arm=arm, checkpoint=checkpoint_name, index=i,
                           seed=seed, split=args.split, seq_len=length, entities=base.entities,
                           excluded_pages=item.excluded_pages, prefix_sha256=digest, gold_pages=item.gold_pages,
                           answer_ids=answers, p_nat=pages, gen_token_ids=generations, metrics=metrics)
                panels[key].append(row)
                examples.append(row)
                elapsed[key] += stage._clock(device) - t0
        decode.cache_clear()
        del host, item, inputs
    return {key: dict(_crossed_summary(rows), n_quartets=len(rows), seq_len=length,
                      eval_sec=elapsed[key], prefix_kv_immutable=True)
            for key, rows in panels.items()}


def _eval_panels(args, reader, copy, tok, routers, seeds, report, examples):
    report["arm_timing_scope"] = (
        "Training includes validation. Evaluation times include all retained checkpoints and charge "
        "cached decodes to the first requester. Shared setup, prefill and KV audits count only toward "
        "wall_sec. eval_crossed_sec includes both lengths."
    )
    for record in report["arms"].values():
        record.update(eval_4k_sec=0., eval_16k_sec=0., eval_crossed_sec=0., eval_legacy_sec=0.)
    panels = (
        ("eval_4k", "eval", _evaluate, seeds, args.seq_len, args.eval_pairs),
        ("crossed_4k", "crossed", _crossed, seeds["crossed"], args.seq_len, args.crossed_pairs),
        ("eval_16k", "eval_16k", _evaluate, seeds, 16384, args.eval_16k_pairs),
        ("crossed_16k", "eval_16k_crossed", _crossed, seeds["crossed_16k"], 16384, args.crossed_16k_pairs),
    )
    for name, stage_name, evaluate, seed, length, count in panels:
        if not count:
            continue
        panel = evaluate(args, reader, copy, tok, routers, seed, length, count, examples)
        for (arm, checkpoint_name), metrics in panel.items():
            record = report["arms"][arm]
            sha = record[checkpoint_name]["sha256"]
            if stage._weights_sha(routers[arm, checkpoint_name]) != sha:
                raise AssertionError(f"{arm} {checkpoint_name} weights changed during {name}")
            metrics["checkpoint_sha256"] = sha
            prefix = "" if checkpoint_name == "final" else "best_"
            # Retain the Stage B panel names for existing analysis scripts.
            record[prefix + name] = record[prefix + stage_name] = metrics
            timer = "eval_crossed_sec" if evaluate is _crossed else name + "_sec"
            record[timer] += metrics["eval_sec"]
    for record in report["arms"].values():
        record["total_arm_sec"] = sum(record[k] for k in (
            "train_sec", "eval_4k_sec", "eval_16k_sec", "eval_crossed_sec"))


def _arguments(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", default="tiny", help="tiny or a local Qwen2.5-1.5B-Instruct directory")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--device")
    ap.add_argument("--seed", type=int, default=81)
    ap.add_argument("--split", choices=("dev",), default="dev", help="pilot evaluation is dev-only")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--stream-mode", choices=MODES, default=MODES[0])
    ap.add_argument("--train-mix", choices=("exchangeable", "mixed", "crossed"), default="mixed")
    ap.add_argument("--key-latch", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--mlp-qpool", action="store_true", help="use an MLP in h12_only (always on in dual modes)")
    ap.add_argument("--residuals", action="store_true", help="enable 0.1-scaled residuals in dual_trainable_ortho")
    ap.add_argument("--lambda-ortho", type=float, default=.1)
    ap.add_argument("--d-state", type=int, default=64)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--init-bias", type=float, default=-3.)
    ap.add_argument("--gdn-decay-bias", type=float, default=9.5)
    ap.add_argument("--normalize-read", action="store_true")
    ap.add_argument("--score-mode", choices=("lse", "amax"), default="lse")
    ap.add_argument("--lr", type=float, default=.002)
    ap.add_argument("--lambda-sparse", type=float, default=.01)
    ap.add_argument("--sparse-warmup-steps", type=int, default=250)
    ap.add_argument("--reader-mode", choices=("copy", "prompt"), default="copy")
    ap.set_defaults(protocol="exchangeable", tie_addr=True, crossed_eval=True, eval_legacy=False)
    # Stage B's tiny fixture uses 512 tokens and writer layer 1.
    defaults = dict(seq_len=(512, 4096), n_cache=(4, 400), steps=(1, 2000), batch_size=(1, 2),
                    copy_steps=(1, 60), val_pairs=(1, 16), val_crossed=(1, 8), eval_pairs=(1, 64),
                    crossed_pairs=(1, 32), eval_16k_pairs=(0, 32))
    for name, (smoke, full) in defaults.items():
        ap.add_argument("--" + name.replace("_", "-"), type=int, help=f"default {smoke} tiny / {full} Qwen")
    ap.add_argument("--crossed-16k-pairs", type=int, help="default min(crossed-pairs, eval-16k-pairs)")
    args = ap.parse_args(argv)
    tiny = args.model_path == "tiny"
    args.device = args.device or ("cpu" if tiny else "cuda")
    for name, (smoke, full) in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, smoke if tiny else full)
    if args.crossed_16k_pairs is None:
        args.crossed_16k_pairs = min(args.crossed_pairs, args.eval_16k_pairs)
    args.arms = [a.strip() for a in args.arms.split(",")]
    if len(args.arms) != len(set(args.arms)) or set(args.arms) - set(ARMS):
        ap.error("expected a unique comma-separated subset of " + ", ".join(ARMS))
    if args.stream_mode != "h12_only":
        args.mlp_qpool = True
        if not args.key_latch:
            ap.error("--no-key-latch applies only to h12_only")
    if args.residuals and args.stream_mode != "dual_trainable_ortho":
        ap.error("--residuals requires dual_trainable_ortho")
    if min(args.seq_len, args.n_cache, args.batch_size, args.val_pairs, args.val_crossed,
           args.eval_pairs, args.crossed_pairs, args.d_state, args.chunk_size, args.lr) <= 0 or min(
            args.steps, args.copy_steps, args.sparse_warmup_steps, args.lambda_sparse,
            args.lambda_ortho, args.eval_16k_pairs, args.crossed_16k_pairs) < 0:
        ap.error("invalid count, learning rate or regularization weight")
    if args.seq_len >= 16384:
        ap.error("16K is reserved for zero-shot transfer")
    return args


def _run(args, examples):
    seeds = {ns: stage.namespace_seed(args.seed, ns) for ns in stage._NAMESPACES}
    torch.manual_seed(seeds["backbone"])
    tiny = args.model_path == "tiny"
    model, tok, opts = _load(args.model_path, args.device, torch.float32 if tiny else torch.bfloat16)
    if tiny:
        tok = stage.TinyTokenizer()
        model.resize_token_embeddings(tok.vocab_size, mean_resizing=False)
        model.requires_grad_(False).eval()
    opts["top_k"] = 1
    reader = RopeAdapter(model, "oracle_evidence", **opts).eval()
    report = dict(settings={k: v for k, v in vars(args).items() if k != "out_json"},
                  reader_settings=opts, namespace_seeds=seeds, torch_version=torch.__version__,
                  manifests=stage.build_manifests(tok), arms={},
                  writer_masks=dict(h12=bench._MASK, h0="XXXX"),
                  cache_dtypes=dict(hidden="bfloat16", token_ids="int32"),
                  crossed_isolation_granularity="page_granular_outside_excluded_directive_pages",
                  checkpoint_selection=["val_crossed_all3 + val_joint4", "-val_ce"])
    copy, losses, sha = stage._copy_reader(args, reader, tok, opts, seeds["copy_reader"])
    report.update(copy_reader_sha256=sha, copy_reader_losses=losses)
    routers = _fit_arms(args, reader, tok, report, seeds)
    _eval_panels(args, reader, copy, tok, routers, seeds, report, examples)
    if args.reader_mode == "copy" and stage._weights_sha(copy.adapters) != sha:
        raise AssertionError("copy reader changed across arms")
    # Every original, rebound and crossed host has exited its SHA-256 audit.
    report["prefix_kv_immutable"] = True
    return report


def _summary(report):
    print("\nRouting rates (%)")
    print("arm          ckpt    len  paired  unrel     J4   both   all3  first   last   same3")
    for arm, record in report["arms"].items():
        for prefix, label in (("", "final"), ("best_", "best")):
            for length in ("4k", "16k"):
                pair = record.get(prefix + "eval_" + length, {})
                crossed = record.get(prefix + "crossed_" + length, {})
                if not (pair or crossed):
                    continue
                rates = [pair.get(k) for k in ("route_paired", "route_unrelated", "route_joint4")]
                rates += [crossed.get(k) for k in ("crossed_both_targets_quartet", "crossed_all3_quartet",
                                                   "combined_paired_when_first", "combined_paired_when_last",
                                                   "p0_eq_p1_eq_p2_rate")]
                cells = " ".join(f"{100 * r:6.1f}" if r is not None else "     -" for r in rates)
                print(f"{arm:12} {label:5} {(pair or crossed)['seq_len']:5}  {cells}")
    print(f"KV immutable={report['prefix_kv_immutable']}  examples={report['example_count']}  "
          f"wall={report['wall_sec']:.1f}s")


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
    _summary(report)
    return report


if __name__ == "__main__":
    main()
