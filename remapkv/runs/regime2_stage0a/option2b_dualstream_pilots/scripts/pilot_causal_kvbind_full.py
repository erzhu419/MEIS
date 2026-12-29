"""CausalKVBind-W16 Stage B+ pilot on local Qwen2.5-1.5B-Instruct.

Run --self-test for the offline CPU checks, or --model-path tiny --out-json
/tmp/kvbind.json for a short run. Only train documents enter optimizer updates.
All arms finish dev checkpoint selection before opening the reporting panels.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import replace
import fcntl
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import tempfile
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parents[4]))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from remapkv import core
from remapkv.regime2 import nope_router_runner as stage
from remapkv.regime2 import stage0a_benchmark as bench
from remapkv.regime2.nope_router import NoPEPageRouter, _mlp, _rmsnorm
from remapkv.regime2.rope_adapter import RopeAdapter
from remapkv.regime2.stage0a_runner import _load, _worlds
import pilot_dualstream_crossed as pilot


ARMS = ("a4_wy", "a4_innov", "a2_gdn", "a3_residual", "slot_memory", "query_blind", "c0_static")


class CausalKVBindDualRouter(NoPEPageRouter):
    """All streams are packed as [h12, h0]. Only the writer is payload-redacted."""

    def __init__(self, hidden, d_state=64, arm="a4_wy", *, window=16, d_bind=32,
                 chunk_size=128, grad_checkpoint=False, init_bias=-4.5, gdn_decay_bias=9.5,
                 n_slots=8, score_mode="lse"):
        if min(window, d_bind) < 1 or d_state > hidden:
            raise ValueError("require positive binding dimensions and d_state <= hidden")
        # Reuse the exact Stage A arm parameters, writer kernels and state packing.
        super().__init__(hidden, d_state, arm, chunk_size, init_bias, gdn_decay_bias,
                         score_mode=score_mode, n_slots=n_slots, key_latch=False)
        del self.k_res, self.v_res, self.q_res, self.latch_net, self.latch_bias, self.W_addr_write
        nn.init.normal_(self.gate_net[-1].weight, std=0.02)
        self.W_ent.requires_grad_(False)
        self.W_addr.requires_grad_(False)
        self.window, self.d_bind = window, d_bind
        self.grad_checkpoint = grad_checkpoint
        self.bind_qk = nn.Linear(hidden, 2 * d_bind, bias=False)
        self.bind_kk = nn.Linear(hidden, 2 * d_bind, bias=False)
        self.bind_log_scale = nn.Parameter(torch.tensor(math.log(4.0)))
        self.rel_pos_bias = nn.Parameter(torch.zeros(2, window))
        self.q_pool = _mlp(hidden, 64, 1)
        self.page_prior = _mlp(hidden, 32, 1)
        self.log_scale = nn.Parameter(torch.tensor(math.log(6.0)))
        self.tau_tok = 0.15

    def _streams(self, packed):
        control, identity = packed.split(self.W_ent.in_features, dim=-1)
        dtype = self.W_ent.weight.dtype
        return _rmsnorm(control.to(dtype)), _rmsnorm(identity.to(dtype))

    def _bind(self, h, identity):
        """Two independent distributions on [t-W+1,t], oldest offset first."""
        w = self.window

        def windows(x):
            # [B,T,head,D] -> [B,T,head,D,W]. No right padding or future keys.
            return F.pad(x, (0, 0, 0, 0, w - 1, 0)).unfold(1, w, 1)

        q = F.normalize(self.bind_qk(h).unflatten(-1, (2, self.d_bind)), dim=-1)
        k = F.normalize(self.bind_kk(h).unflatten(-1, (2, self.d_bind)), dim=-1)
        scale = self.bind_log_scale.exp().clamp(1., 12.)
        scores = scale * (q.unsqueeze(-1) * windows(k)).sum(-2)
        src_pos = torch.arange(h.size(1), device=h.device)[:, None] + torch.arange(1 - w, 1, device=h.device)
        scores = (scores + self.rel_pos_bias).masked_fill((src_pos < 0)[:, None, :], -1e9)
        weights = scores.softmax(-1)
        values = torch.stack((self.W_ent(identity), self.W_addr(identity)), dim=2)
        return (windows(values) * weights.unsqueeze(-2)).sum(-1).unbind(2)

    def _scan(self, writer_hidden, cut_positions):
        batch, length, _ = writer_hidden.shape
        boundaries = set(cut_positions.values())
        if any(not isinstance(t, int) or not 0 <= t <= length for t in boundaries):
            raise ValueError("cuts must be integer prefix lengths within the writer sequence")
        if self.arm == "c0_static":
            state = self.gate_bias.new_zeros((batch, self.d_state, self.d_state))
            return state, state.new_zeros(batch, length), dict.fromkeys(cut_positions, state), None

        h, identity = self._streams(writer_hidden)
        bound_e, bound_v = self._bind(h, identity)
        keys, valid_k = core.signed_norm(bound_e)
        values, valid_v = core.signed_norm(bound_v)
        valid = valid_k & valid_v
        logits = self.gate_net(h).squeeze(-1) + self.gate_bias
        decay = None
        if self.arm == "a2_gdn":
            decay = (self.decay_net(h).squeeze(-1) + self.decay_bias).sigmoid()
        if self.arm == "slot_memory":
            M = F.normalize(self.K_slot, dim=-1).expand(batch, -1, -1)
            G = self.V_slot.expand(batch, -1, -1)
        else:
            M = h.new_zeros((batch, self.d_state, self.d_state))
            G = torch.zeros_like(M)

        def advance(m, g, start, end):
            inputs = (m, g, keys[:, start:end], values[:, start:end], logits[:, start:end],
                      valid[:, start:end], None if decay is None else decay[:, start:end])
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                return checkpoint(self._write_chunk, *inputs, use_reentrant=False)
            return self._write_chunk(*inputs)

        snapshots = {0: self._readable_state(M, G)} if 0 in boundaries else {}
        gates = []
        for start in range(0, length, self.chunk_size):
            end = min(length, start + self.chunk_size)
            for t in boundaries:
                if start < t < end:
                    # Replay a partial chunk independently. The original boundary
                    # controls projection, admission statistics and slot assignment.
                    m, g, _ = advance(M, G, start, t)
                    snapshots[t] = self._readable_state(m, g)
            M, G, alpha = advance(M, G, start, end)
            gates.append(alpha)
            if end in boundaries:
                snapshots[end] = self._readable_state(M, G)
        alphas = torch.cat(gates, -1) if gates else logits
        return self._readable_state(M, G), alphas, {k: snapshots[t] for k, t in cut_positions.items()}, None

    def build_state_with_cuts(self, writer_hidden, cut_positions, *, return_latch=False):
        # Stage B consumes (cuts, optional latch). Keep only a detached scalar
        # for the pair ledger so measuring gate activity needs no second scan.
        with torch.autocast(device_type=writer_hidden.device.type, enabled=False):
            _, alphas, cuts, _ = self._scan(writer_hidden, cut_positions)
            self.last_mean_alpha = alphas.detach().mean()
            return (cuts, None) if return_latch else cuts

    def _query(self, question):
        if self.arm == "query_blind":
            return core.signed_norm(self.q_const)[0].expand(question.size(0), -1), None
        h, identity = self._streams(question)
        pooled = (self.q_pool(h).softmax(-2) * identity).sum(-2)
        return core.signed_norm(self.W_ent(pooled))[0], pooled

    def _read_query(self, q_hat, pooled, M, zero_state):
        if self.arm == "c0_static":
            return self.static_q(q_hat)
        if zero_state:
            r = torch.zeros_like(M[..., 0, :])
        elif self.arm == "slot_memory":
            K, V = M.chunk(2, dim=-2)
            weights = (K @ q_hat.unsqueeze(-1) / math.sqrt(self.d_state)).softmax(-2)
            r = (weights.mT @ V).squeeze(-2)
        else:
            r = (M @ q_hat.unsqueeze(-1)).squeeze(-1)
        if self.arm == "a3_residual":
            return self.W_addr(_rmsnorm(pooled + self.res_up(r)))
        return r

    def _read(self, q_h12, M, zero_state):
        return self._read_query(*self._query(q_h12), M, zero_state)

    def encode_archive_addresses(self, archive):
        h, identity = self._streams(archive)
        return core.signed_norm(self.W_addr(identity))[0], self.page_prior(h).squeeze(-1)

    def score_pages(self, q_h12, M, arch_addr, page_size, n_remote, excluded_pages=(), *,
                    zero_state=False, return_read_norm=False, return_query=False):
        addr, pt = arch_addr
        stop = n_remote * page_size
        if min(n_remote, page_size) < 1 or stop > addr.size(1):
            raise ValueError("expected complete remote pages")
        if isinstance(excluded_pages, int):
            excluded_pages = (excluded_pages,)
        if any(not 0 <= p < n_remote for p in excluded_pages):
            raise ValueError("invalid excluded page")
        q_hat, pooled = self._query(q_h12)
        r = self._read_query(q_hat, pooled, M, zero_state)
        batch = torch.broadcast_shapes(q_h12.shape[:1], M.shape[:1], addr.shape[:1])
        r = r.expand(*batch, -1)
        pages_tok = (addr[:, :stop] @ r.unsqueeze(-1)).reshape(*batch, n_remote, page_size)
        if self.score_mode == "amax":
            state_score = pages_tok.amax(-1)
        else:
            state_score = self.tau_tok * torch.logsumexp(pages_tok / self.tau_tok, dim=-1)
        prior = .25 * torch.logsumexp(pt[:, :stop].unflatten(1, (n_remote, page_size)) / .25, dim=-1)
        logits = state_score * self.log_scale.exp().clamp(1., 64.) + prior
        for page in (0, *excluded_pages):
            logits[:, page] = -1e9
        if return_read_norm:
            return logits, r.norm(dim=-1)
        return (logits, q_hat) if return_query else logits


def _features_sha256(items):
    """Check actual CPU features and labels separately from Stage B's manifest hash."""
    digest = hashlib.sha256()
    for item in items:
        digest.update(stage._sha([item.excluded_pages, item.gold_pages]).encode())
        tensors = (item.writer_h12, *item.page_h12, item.archive_h12, *item.question_h12,
                   item.writer_ids, item.archive_ids, *item.question_ids)
        for t in tensors:
            digest.update(f"{tuple(t.shape)}/{t.dtype}\n".encode())
            digest.update(t.contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def _cache(args, reader, tok, seeds, report):
    """Persist the pilot's exact train/dev manifests and CPU feature tensors."""
    key = {k: getattr(args, k) for k in ("model_path", "seed", "seq_len", "n_cache",
                                         "train_mix", "val_pairs", "val_crossed")}
    digest = stage._sha(key)
    report.update(cache_key_sha256=digest, cache_hit=False)

    def build():
        train, train_sha, train_info = pilot._cache(args, reader, tok, seeds, train=True)
        val, val_sha, val_info = pilot._cache(args, reader, tok, seeds, train=False)
        report.update(cache_sha256=train_sha, validation_sha256=val_sha,
                      cache=train_info, validation_cache=val_info)
        return train, val

    if args.cache_dir is None:
        return build()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    path = args.cache_dir / f"cache_{args.seed}_{args.n_cache}_{args.seq_len}_{args.train_mix}_{digest}.pt"
    report["cache_file"] = str(path)
    # The second job waits for the first prefill. mmap lets siblings share the
    # large CPU tensors. Only plain dicts, tuples and tensors cross this boundary.
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        saved = None
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            meta = saved["metadata"]
            if saved["key"] != key or saved["digest"] != stage._sha([key, meta]):
                raise ValueError(f"wrong cache key or manifest digest in {path}")
        if saved is None or saved.get("format") != 1:
            print(f"Building cache {path}", flush=True)
            train, val = build()
            report.update(cache_features_sha256=_features_sha256(train),
                          validation_features_sha256=_features_sha256(val))
            meta = {k: report[k] for k in ("cache_sha256", "validation_sha256", "cache", "validation_cache",
                                           "cache_features_sha256", "validation_features_sha256")}
            payload = dict(format=1, key=key, metadata=meta, digest=stage._sha([key, meta]),
                           train=list(map(vars, train)), val=list(map(vars, val)))
            with tempfile.TemporaryDirectory(dir=args.cache_dir) as tmp:
                tmp_path = Path(tmp) / path.name
                torch.save(payload, tmp_path)
                os.replace(tmp_path, path)
            return train, val

    # Once mapped, verification can run concurrently in all waiting jobs.
    train = [pilot.Item(**item) for item in saved["train"]]
    val = [pilot.Item(**item) for item in saved["val"]]
    if (len(train) != args.n_cache or len(val) != args.val_pairs + args.val_crossed
            or meta["cache"]["split"] != "train" or meta["validation_cache"]["split"] != "dev"):
        raise ValueError(f"wrong panel sizes or splits in {path}")
    if (_features_sha256(train) != meta["cache_features_sha256"]
            or _features_sha256(val) != meta["validation_features_sha256"]):
        raise ValueError(f"cache feature digest mismatch in {path}")
    report.update(meta, cache_hit=True)
    print(f"Cache hit {path}", flush=True)
    return train, val


@torch.no_grad()
def _inputs(reader, item):
    writer, h0, questions = item.inputs(reader.backbone, True)
    archive = torch.cat((item.archive_h12.to(h0.device), h0), -1)
    return writer, archive, questions


def _score(router, size, inputs, excluded):
    writer, archive, questions = inputs
    states, alphas = router.build_state(writer)
    addresses = router.encode_archive_addresses(archive)
    scored = [router.score_pages(q, states, addresses, size, archive.size(1) // size, excluded,
                                 return_query=True) for q in questions]
    logits, queries = zip(*scored)
    return torch.stack(logits, dim=1), alphas, torch.cat(queries)


def _forward(router, reader, item):
    logits, alphas, qm = _score(router, reader.page_size, _inputs(reader, item), item.excluded_pages)
    gold = logits.new_tensor(item.gold_pages, dtype=torch.long)
    # Average over worlds first, giving each question the same weight.
    query_ce = F.cross_entropy(logits.transpose(1, 2), gold, reduction="none").mean(0)
    return query_ce, alphas.mean(), qm, logits, gold


def _sparse_weight(args, arm, step):
    if arm == "c0_static":
        return 0.
    if args.sparse_ramp_steps <= 0:
        return args.lambda_sparse if step >= args.sparse_warmup_steps else 0.
    progress = min(1., max(0., (step - args.sparse_warmup_steps) / args.sparse_ramp_steps))
    return args.lambda_sparse * progress


def _objective(args, arm, query_ce, am, qm, sparse_weight):
    ce = query_ce.mean()
    sp_loss = qdiv = ce.new_zeros(())
    if arm != "c0_static":
        floor = args.target_alpha_min
        ceil = args.target_alpha_max
        sp_loss = (sparse_weight * am
                   + args.anti_extinct * F.relu(floor - am) / max(floor, 1e-6)
                   + args.anti_flood * F.relu(am - ceil) / max(ceil, 1e-6))
    if arm not in ("query_blind", "c0_static"):
        count = qm.size(0)
        off = qm @ qm.mT - torch.eye(count, device=qm.device, dtype=qm.dtype)
        qdiv = off.square().sum() / (count * (count - 1))
    loss = ce + sp_loss + args.lambda_qdiv * qdiv
    return loss, torch.stack((ce, am, sp_loss, qdiv, loss)).detach()


@torch.no_grad()
def _validate(router, reader, val):
    router.eval()
    pairs, crossed, totals = [], [], []
    for item in val:
        query_ce, am, _, logits, gold = _forward(router, reader, item)
        if router.arm == "query_blind" and not torch.equal(logits, logits[:, :1].expand_as(logits)):
            raise AssertionError("query-blind validation logits depend on the question")
        totals.append(torch.stack((query_ce.mean(), am)))
        hit = logits.argmax(-1).eq(gold)
        if hit.size(1) == 2:
            pairs.append(torch.stack((*query_ce, hit[:, 0].all(), hit[0, 1], hit[1, 1], hit.all())))
        else:
            crossed.append(torch.stack((query_ce.mean(), hit[:, :2].all(), hit.all())))
    ce, alpha = torch.stack(totals).double().mean(0).tolist()
    ce_t, ce_u, paired, ctrl, rev, joint = torch.stack(pairs).double().mean(0).tolist()
    ce_x, both, all3 = torch.stack(crossed).double().mean(0).tolist()
    return dict(val_ce=ce, mean_alpha=alpha, val_target_ce=ce_t, val_unrelated_ce=ce_u,
                val_crossed_ce=ce_x, val_target_paired=paired, val_unrelated_ctrl=ctrl,
                val_unrelated_rev=rev, val_unrelated=.5 * (ctrl + rev), val_joint4=joint,
                val_crossed_both=both, val_crossed_all3=all3)


def _train(args, router, reader, cache, val, seed):
    params = [p for p in router.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)

    def lr_factor(step_idx):
        warm = args.lr_warmup_steps
        if warm > 0 and step_idx < warm:
            return (step_idx + 1) / warm
        span = max(1, args.steps - warm)
        prog = min(1., max(0., (step_idx - warm) / span))
        return .1 + .45 * (1. + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    order = stage.epoch_indices(len(cache), seed)
    usage = [0] * len(cache)
    recent = deque(maxlen=100)
    draws, history, checks = [], [], []
    best_score = best = best_weights = None
    for step in range(1 if args.steps else 0, args.steps + 1):
        if step:
            router.train()
            opt.zero_grad(set_to_none=True)
            totals = router.log_scale.new_zeros(5)
            n_crossed = 0
            sw = _sparse_weight(args, router.arm, step)
            for _ in range(args.batch_size):
                i = next(order)
                draws.append((step, i))
                usage[i] += 1
                item = cache[i]
                n_crossed += int(len(item.excluded_pages) == 2)
                loss, stats = _objective(args, router.arm, *_forward(router, reader, item)[:3], sw)
                (loss / args.batch_size).backward()
                totals += stats / args.batch_size
            norm = nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            lr = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            ce, am, sp, qdiv, total = totals.tolist()
            recent.append(ce)
            history.append(dict(step=step, ce=ce, ma100_ce=statistics.fmean(recent), mean_alpha=am,
                                loss=total, sp_loss=sp, qdiv=qdiv, n_crossed=n_crossed,
                                lambda_sparse=sw, grad_norm=norm.item(), lr=lr))
        if step % 250 == 0 or step == args.steps:
            result = dict(step=step, **_validate(router, reader, val), sha256=stage._weights_sha(router))
            checks.append(result)
            score = (result["val_joint4"] + result["val_crossed_all3"], -result["val_ce"])
            if best_score is None or score > best_score:
                best_score, best = score, result
                best_weights = {k: v.detach().cpu().clone() for k, v in router.state_dict().items()}
            fields = ("val_ce", "val_target_paired", "val_unrelated", "val_joint4",
                      "val_crossed_both", "val_crossed_all3", "mean_alpha")
            print(f"{router.arm:12} step {step:4d}  " + "  ".join(f"{k}={result[k]:.5f}" for k in fields),
                  flush=True)

    distinct = sum(n > 0 for n in usage)
    if max(usage) - min(usage) > 1 or distinct != min(len(cache), args.steps * args.batch_size):
        raise AssertionError("cache epoch violated without-replacement sampling")
    return dict(cache_usage_min=min(usage), cache_usage_max=max(usage), cache_distinct_count=distinct,
                presentation_order_sha256=stage._sha(draws), cache_usage_distinct_count=distinct,
                ma100_ce=statistics.fmean(recent) if recent else None, train=history, validation=checks,
                final=checks[-1], best=best, best_val_joint4=max(checks, key=lambda x: (
                    x["val_joint4"], -x["val_ce"])),
                gradients_finite=all(math.isfinite(x["grad_norm"]) for x in history)), best_weights


def shared_init_sha256(router):
    # Stage A's list of shared prefixes predates the binder and page prior.
    # The WY master has no private weights. Match stage._weights_sha(master).
    private = {"stats", "decay_net", "decay_bias", "res_up", "K_slot", "V_slot", "q_const"}
    digest = hashlib.sha256()
    for name, value in sorted(router.state_dict().items()):
        if name.split(".", 1)[0] not in private:
            digest.update(name.encode())
            digest.update(value.contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def _fit_arms(args, reader, tok, report, seeds):
    cache, val = _cache(args, reader, tok, seeds, report)
    hp = {k: getattr(args, k) for k in ("d_state", "window", "d_bind", "n_slots", "chunk_size",
                                        "grad_checkpoint", "init_bias", "gdn_decay_bias", "score_mode")}
    hidden, device = reader.backbone.config.hidden_size, reader.backbone.device
    torch.manual_seed(seeds["master_init"])
    master = CausalKVBindDualRouter(hidden, **hp)
    shared = sum(p.numel() for p in master.parameters())
    report["shared_init_sha256"] = stage._weights_sha(master)
    routers = {}
    for arm in args.arms:
        torch.manual_seed(stage.namespace_seed(seeds["master_init"], arm))
        router = CausalKVBindDualRouter(hidden, arm=arm, **hp)
        # Copy every shared tensor, including the frozen projections, by value.
        incompatible = router.load_state_dict(master.state_dict(), strict=False)
        sha = shared_init_sha256(router)
        if incompatible.unexpected_keys or sha != report["shared_init_sha256"]:
            raise AssertionError(f"{arm} shared initialization drifted")
        router.to(device)
        start = stage._clock(device)
        record, best_weights = _train(args, router, reader, cache, val, seeds["train_order"])
        total = sum(p.numel() for p in router.parameters())
        record.update(train_sec=stage._clock(device) - start, shared_init_sha256=sha,
                      param_count=dict(total=total, shared=shared, arm_extra=total - shared),
                      trainable_params=sum(p.numel() for p in router.parameters() if p.requires_grad))
        for name in ("W_ent", "W_addr"):
            w = getattr(router, name).weight
            original = getattr(master, name).weight
            if (w.requires_grad or not torch.equal(w.cpu(), original)
                    or not torch.equal(best_weights[name + ".weight"], original)):
                raise AssertionError(f"{arm} {name} changed during training")
        record["frozen_projections_immutable"] = True
        order = record["presentation_order_sha256"]
        if report.setdefault("presentation_order_sha256", order) != order:
            raise AssertionError("training presentation order differed between arms")
        report["arms"][arm] = record
        routers[arm, "final"] = router.eval()
        record["best_eval_checkpoint"] = "final"
        if record["best"]["step"] != args.steps:
            best = CausalKVBindDualRouter(hidden, arm=arm, **hp)
            best.load_state_dict(best_weights)
            routers[arm, "best"] = best.to(device).eval()
            record["best_eval_checkpoint"] = "best"
    return routers


def _pair_rows(args, reader, copy, tok, routers, length, seed, index, fresh_seed):
    """Use Stage B's four cuts, swap, zero, fixed-page and rerouted interventions."""
    device, size = reader.backbone.device, reader.page_size
    pair = stage._pair(args, reader, tok, length, args.split, seed, index)
    c, r = _worlds(pair)
    host, item = pilot._prefill(reader, tok, pair)
    writer, archive, questions = _inputs(reader, item)
    start = c.directive_page * size
    feat = stage._Features(archive, writer[:1], writer[1:, start:start + size], questions,
                           c.directive_page, (c.gold_page, r.gold_page), c.unrelated_gold_page)
    manifest = stage.build_manifests(tok)[args.split]
    fresh = bench.rebind_archive_payloads(pair, tok, fresh_seed)
    new_host = stage._neutral_host(reader, tok, fresh)
    stop = archive.size(1)
    ids = pilot._archive_ids(tok, fresh, stop).to(device)
    # Both streams change on rebind. Only the router sees this packed view.
    fresh_archive = torch.cat((new_host.writer_hidden[:, :stop], reader.backbone.get_input_embeddings()(ids)), -1)
    fresh_features = replace(new_host, writer_hidden=fresh_archive)

    @lru_cache(maxsize=None)
    def decode(endpoint, intervention, question, page):
        # A separate swap key keeps the reader exchange test independent.
        return stage._decode(reader if endpoint == "frozen" else copy,
                             new_host if intervention == "fresh" else host,
                             question, page, item.excluded_pages)

    with stage._audit(host) as digest, stage._audit(new_host) as rebound:
        if digest == rebound:
            raise AssertionError("fresh payloads did not change the decoder cache")
        for key, router in routers.items():
            t0 = stage._clock(device)
            arm, checkpoint_name = key
            row = dict(kind="pair", protocol=args.protocol, arm=arm, checkpoint=checkpoint_name,
                       index=index, seq_len=length, split=pair.split, seed=seed, rebind_seed=fresh_seed,
                       entities=(c.entity, c.unrelated_entity), gold_pages=feat.gold,
                       unrelated_gold_page=feat.unrelated, excluded_pages=item.excluded_pages,
                       answers=(c.answer, r.answer), answer_ids=(c.answer_ids, r.answer_ids),
                       unrelated_answer=c.unrelated_answer, unrelated_answer_ids=c.unrelated_answer_ids,
                       fresh_answers=[w.answer for w in _worlds(fresh)],
                       fresh_answer_ids=[w.answer_ids for w in _worlds(fresh)],
                       prefix_sha256=digest, fresh_prefix_sha256=rebound,
                       **stage._route_pair(router, feat, pair, fresh_features, manifest))
            row["metrics"]["mean_alpha"] = router.last_mean_alpha.item()
            for endpoint in ("frozen", "copy"):
                stage._generate_pair(row, pair, fresh, tok, decode, endpoint, prompt=False)
            pilot._pair_forensics(row)
            yield key, row, stage._clock(device) - t0


def _crossed_rows(args, reader, copy, tok, routers, length, seed, index):
    device = reader.backbone.device
    doc = stage.make_crossed_quartet(tok, length, args.split, seed, index,
                                     page_size=reader.page_size, local_window=reader.local_window)
    host, item = pilot._prefill(reader, tok, doc)
    inputs = _inputs(reader, item)
    base = doc.worlds[0]
    answers = [[bench._encode(tok, a) for a in w.answers] for w in doc.worlds]

    @lru_cache(maxsize=None)
    def decode(endpoint, j, page):
        return stage._decode(reader if endpoint == "frozen" else copy, host,
                             base.question_ids[j], page, item.excluded_pages)

    def scores(predictions, gold):
        hits = [[p == g for p, g in zip(pred, want, strict=True)]
                for pred, want in zip(predictions, gold, strict=True)]
        return stage._crossed_metrics(hits)

    with stage._audit(host) as digest:
        for key, router in routers.items():
            t0 = stage._clock(device)
            arm, checkpoint_name = key
            logits, alphas, _ = _score(router, reader.page_size, inputs, item.excluded_pages)
            pages = logits.argmax(-1).tolist()
            metrics = scores(pages, item.gold_pages)
            metrics.update(mean_alpha=alphas.mean().item(),
                           p0_eq_p1_rate=statistics.fmean(a == b for a, b, _ in pages),
                           p0_eq_p1_eq_p2_rate=statistics.fmean(a == b == c for a, b, c in pages))
            if arm == "query_blind" and (metrics["crossed_both_targets_quartet"]
                                         or metrics["p0_eq_p1_eq_p2_rate"] != 1.):
                raise AssertionError("constant-query control used entity information")
            generations = {}
            for endpoint in ("frozen", "copy"):
                gen = [[decode(endpoint, j, p) for j, p in enumerate(pred)] for pred in pages]
                generations[endpoint] = gen
                metrics.update({f"{endpoint}_gen_{k}": v for k, v in scores(gen, answers).items()})
            row = dict(kind="crossed", arm=arm, checkpoint=checkpoint_name, index=index,
                       seed=seed, split=args.split, seq_len=length, entities=base.entities,
                       excluded_pages=item.excluded_pages, prefix_sha256=digest, gold_pages=item.gold_pages,
                       answer_ids=answers, p_nat=pages, gen_token_ids=generations, metrics=metrics)
            yield key, row, stage._clock(device) - t0


def _balanced(panel):
    if panel is None:
        return None
    n = panel["n_pairs"]
    target = sum(round(panel["route_" + world] * n) for world in ("ctrl", "rev"))
    unrelated = sum(round(panel["route_unrelated_" + world] * n) for world in ("ctrl", "rev"))
    return dict(target_hits=target, unrelated_hits=unrelated, total_hits=target + unrelated,
                denominator=4 * n, accuracy=(target + unrelated) / (4 * n))


def _diagnostics(arm, record):
    history = record["train"]
    minimum = min(history, key=lambda x: x["ce"], default={})
    below = [x["ce"] < math.log(2.) for x in history]
    record["steps_below_ln2"] = sum(below)
    record["ce_bound"] = dict(steps_below_ln2=sum(below), total_steps=len(below),
                              last100_below_ln2=sum(below[-100:]), ma100_ce=record["ma100_ce"],
                              min_ce=minimum.get("ce"), min_ce_step=minimum.get("step"))
    for length in ("4k", "16k"):
        balanced = _balanced(record.get("eval_" + length))
        record["balanced_routing_" + length] = balanced
        if arm == "query_blind" and balanced and balanced["accuracy"] > .5:
            raise AssertionError("query-blind balanced accuracy exceeded 50%")


@torch.no_grad()
def _eval_panels(args, reader, copy, tok, routers, seeds, report, examples):
    report["arm_timing_scope"] = (
        "Training includes validation. Evaluation includes all retained checkpoints and charges "
        "cached decodes to the first requester. Shared prefill and audits count only toward wall_sec."
    )
    for record in report["arms"].values():
        record.update(eval_4k_sec=0., eval_16k_sec=0., eval_crossed_sec=0., eval_legacy_sec=0.)
    panels = (
        ("eval_4k", "eval", args.seq_len, args.eval_pairs),
        ("crossed_4k", "crossed", args.seq_len, args.crossed_pairs),
        ("eval_16k", "eval_16k", 16384, args.eval_16k_pairs),
        ("crossed_16k", "eval_16k_crossed", 16384, args.crossed_16k_pairs),
    )
    for name, alias, length, count in panels:
        if not count:
            continue
        crossed = name.startswith("crossed")
        seed = random.Random(seeds["crossed" if name == "crossed_4k" else name]).getrandbits(63)
        rebind = random.Random(stage.namespace_seed(seeds["rebind"], length))
        rows = {key: [] for key in routers}
        elapsed = Counter()
        for i in range(count):
            inputs = (args, reader, copy, tok, routers, length, seed, i)
            results = _crossed_rows(*inputs) if crossed else _pair_rows(*inputs, rebind.getrandbits(63))
            for key, row, sec in results:
                rows[key].append(row)
                examples.append(row)
                elapsed[key] += sec
        for key, panel in rows.items():
            arm, checkpoint_name = key
            record = report["arms"][arm]
            sha = record[checkpoint_name]["sha256"]
            if stage._weights_sha(routers[key]) != sha:
                raise AssertionError(f"{arm} {checkpoint_name} weights changed during {name}")
            if crossed:
                metrics = dict(pilot._crossed_summary(panel), n_quartets=count, seq_len=length,
                               prefix_kv_immutable=True)
            else:
                metrics = dict(stage._summarize(panel), protocol=args.protocol)
            metrics.update(checkpoint_sha256=sha, eval_sec=elapsed[key])
            prefix = "" if checkpoint_name == "final" else "best_"
            record[prefix + name] = record[prefix + alias] = metrics
            record["eval_crossed_sec" if crossed else name + "_sec"] += elapsed[key]
    for arm, record in report["arms"].items():
        _diagnostics(arm, record)
        record["total_arm_sec"] = sum(record[k] for k in (
            "train_sec", "eval_4k_sec", "eval_16k_sec", "eval_crossed_sec"))


def _arguments(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="run the fixed seven-arm tiny CPU checks")
    ap.add_argument("--model-path", default="tiny", help="tiny or a local Qwen2.5-1.5B-Instruct directory")
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--cache-dir", type=Path)
    ap.add_argument("--device")
    ap.add_argument("--seed", type=int, default=81)
    ap.add_argument("--split", choices=("dev",), default="dev")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--train-mix", choices=("exchangeable", "mixed", "crossed"), default="mixed")
    ap.add_argument("--window", "--bind-window", type=int, default=16)
    ap.add_argument("--d-bind", type=int, default=32)
    ap.add_argument("--d-state", type=int, default=64)
    ap.add_argument("--n-slots", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--init-bias", type=float, default=-3.5)
    ap.add_argument("--gdn-decay-bias", type=float, default=9.5)
    ap.add_argument("--score-mode", choices=("lse", "amax"), default="lse")
    ap.add_argument("--lr", type=float, default=.001)
    ap.add_argument("--lr-warmup-steps", type=int, default=50)
    ap.add_argument("--lambda-sparse", type=float, default=.12)
    ap.add_argument("--sparse-warmup-steps", type=int, default=150)
    ap.add_argument("--sparse-ramp-steps", type=int, default=450)
    ap.add_argument("--anti-extinct", type=float, default=.5)
    ap.add_argument("--target-alpha-min", type=float, default=.002)
    ap.add_argument("--anti-flood", type=float, default=1.0)
    ap.add_argument("--target-alpha-max", type=float, default=.08)
    ap.add_argument("--lambda-qdiv", type=float, default=1.)
    ap.add_argument("--copy-steps", type=int, default=60)
    ap.set_defaults(protocol="exchangeable", reader_mode="copy", crossed_eval=True, eval_legacy=False)
    defaults = dict(seq_len=(512, 4096), n_cache=(4, 800), steps=(3, 2000), batch_size=(1, 2),
                    val_pairs=(2, 16), val_crossed=(2, 8), eval_pairs=(2, 128),
                    crossed_pairs=(2, 64), eval_16k_pairs=(0, 64))
    for name, (smoke, full) in defaults.items():
        ap.add_argument("--" + name.replace("_", "-"), type=int, help=f"default {smoke} tiny / {full} Qwen")
    ap.add_argument("--crossed-16k-pairs", type=int, help="default min(32, crossed-pairs, eval-16k-pairs)")
    args = ap.parse_args(argv)
    if not args.out_json and not args.self_test:
        ap.error("--out-json is required unless running --self-test")
    tiny = args.model_path == "tiny"
    args.device = args.device or ("cpu" if tiny else "cuda")
    for name, (smoke, full) in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, smoke if tiny else full)
    if args.crossed_16k_pairs is None:
        args.crossed_16k_pairs = min(32, args.crossed_pairs, args.eval_16k_pairs)
    args.arms = [a.strip() for a in args.arms.split(",")]
    if len(args.arms) != len(set(args.arms)) or set(args.arms) - set(ARMS):
        ap.error("expected a unique comma-separated subset of " + ", ".join(ARMS))
    if min(args.seq_len, args.n_cache, args.batch_size, args.val_pairs, args.val_crossed,
           args.window, args.d_bind, args.d_state, args.n_slots, args.chunk_size, args.lr,
           args.target_alpha_max) <= 0 or min(
            args.steps, args.copy_steps, args.lr_warmup_steps, args.lambda_sparse,
            args.sparse_warmup_steps, args.sparse_ramp_steps, args.anti_extinct, args.target_alpha_min,
            args.anti_flood, args.lambda_qdiv, args.eval_pairs, args.crossed_pairs,
            args.eval_16k_pairs, args.crossed_16k_pairs) < 0:
        ap.error("invalid count, dimension, learning rate or regularization weight")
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
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "out_json"}
    report = dict(settings=settings, architecture=f"CausalKVBind-W{args.window}", reader_settings=opts,
                  namespace_seeds=seeds, torch_version=torch.__version__, manifests=stage.build_manifests(tok),
                  arms={}, writer_masks=dict(h12=bench._MASK, h0="XXXX"),
                  cache_dtypes=dict(hidden="bfloat16", token_ids="int32"),
                  crossed_isolation_granularity="page_granular_outside_excluded_directive_pages",
                  checkpoint_selection=["val_joint4 + val_crossed_all3", "-val_ce"])
    copy, losses, sha = stage._copy_reader(args, reader, tok, opts, seeds["copy_reader"])
    report.update(copy_reader_sha256=sha, copy_reader_losses=losses)
    routers = _fit_arms(args, reader, tok, report, seeds)
    before = stage._weights_sha(copy.adapters)
    if before != sha or copy.adapters.writer is not None:
        raise AssertionError("copy reader changed before evaluation or has a writer")
    _eval_panels(args, reader, copy, tok, routers, seeds, report, examples)
    after = stage._weights_sha(copy.adapters)
    if after != sha:
        raise AssertionError("copy reader changed during evaluation")
    report.update(copy_reader_sha256_before_eval=before, copy_reader_sha256_after_eval=after,
                  prefix_kv_immutable=True if examples else None)
    return report


def _summary(report):
    print("\n                       |           Routing (%)           |          copy_gen (%)")
    print("arm          ckpt    len |  pair  unrel     J4   both   all3 |  pair  unrel     J4   both   all3")
    for arm, record in report["arms"].items():
        for prefix, label in (("", "final"), ("best_", "best")):
            for length in ("4k", "16k"):
                pair = record.get(prefix + "eval_" + length, {})
                crossed = record.get(prefix + "crossed_" + length, {})
                if not (pair or crossed):
                    continue
                cells = []
                for endpoint in ("route_", "copy_gen_"):
                    rates = [pair.get(endpoint + k) for k in ("paired", "unrelated", "joint4")]
                    x = "" if endpoint == "route_" else endpoint
                    rates += [crossed.get(x + "crossed_" + k + "_quartet") for k in ("both_targets", "all3")]
                    cells.append(" ".join(f"{100 * r:6.1f}" if r is not None else "     -" for r in rates))
                print(f"{arm:12} {label:5} {(pair or crossed)['seq_len']:5} |" + " |".join(cells))
    print(f"KV immutable={report['prefix_kv_immutable']}  examples={report['example_count']}  "
          f"wall={report['wall_sec']:.1f}s")


def _execute(args):
    start = time.perf_counter()
    examples = []
    report = _run(args, examples)
    path = args.out_json
    sibling = path.with_name(path.stem + "_examples.jsonl")
    lines = "".join(json.dumps(row, allow_nan=False) + "\n" for row in examples).encode()
    report.update(examples=sibling.name, examples_sha256=hashlib.sha256(lines).hexdigest(),
                  example_count=len(examples), wall_sec=time.perf_counter() - start)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    sibling.write_bytes(lines)
    path.write_text(payload, encoding="utf-8")
    _summary(report)
    return report


@torch.no_grad()
def _check_causality():
    torch.manual_seed(811)
    writer = torch.randn(2, 289, 128)
    cut = 147
    changed = writer.clone()
    changed[:, cut:] = 3 * torch.randn_like(changed[:, cut:])
    positions = dict(M_I=13, M_B=128, M_D=cut, M_F=writer.size(1))

    def exact(a, b, label):
        error = (a - b).abs().amax().item()
        if error != 0.:
            raise AssertionError(f"{arm} {label} max absolute error {error}")

    for arm in ARMS:
        router = CausalKVBindDualRouter(64, arm=arm).eval()
        if arm == "a4_innov":
            # Make the probe sensitive to a change in pre-chunk statistics.
            router.stats.weight.fill_(.8)
        e, v = router._bind(*router._streams(writer))
        e2, v2 = router._bind(*router._streams(changed))
        exact(e[:, :cut], e2[:, :cut], "bound_e")
        exact(v[:, :cut], v2[:, :cut], "bound_v")
        if torch.equal(e[:, cut:], e2[:, cut:]) or torch.equal(v[:, cut:], v2[:, cut:]):
            raise AssertionError("suffix perturbation had no effect on binding")
        state, _ = router.build_state(writer)
        cuts = router.build_state_with_cuts(writer, positions)
        mutated = router.build_state_with_cuts(changed, positions)
        for name in ("M_I", "M_B", "M_D"):
            exact(cuts[name], mutated[name], name)
        exact(cuts["M_F"], state, "final state after snapshot replay")
        if arm == "query_blind":
            q = torch.randn(1, 9, 128)
            archive = router.encode_archive_addresses(writer[:, :256])
            logits = router.score_pages(q, state, archive, 32, 8, (3,))
            other = router.score_pages(torch.full_like(q, math.nan), state, archive, 32, 8, (3,))
            exact(logits, other, "query-blind logits")
        if arm == "c0_static":
            exact(state, torch.zeros_like(state), "static state")
    print("PASS causal bound_e, bound_v, cut states and final replay across seven arms (max diff 0.0)")


def _self_test(path):
    _check_causality()
    args = _arguments(["--model-path", "tiny", "--device", "cpu", "--steps", "3", "--n-cache", "4",
                       "--val-pairs", "2", "--val-crossed", "2", "--eval-pairs", "2",
                       "--crossed-pairs", "2", "--eval-16k-pairs", "0", "--out-json", str(path)])
    _execute(args)
    report = json.loads(path.read_text(encoding="utf-8"))
    raw = path.with_name(report["examples"]).read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert hashlib.sha256(raw).hexdigest() == report["examples_sha256"]
    assert report["example_count"] == len(rows) == 4 * len(ARMS)
    assert tuple(report["arms"]) == ARMS and report["prefix_kv_immutable"] is True
    assert report["copy_reader_sha256"] == report["copy_reader_sha256_before_eval"] == report[
        "copy_reader_sha256_after_eval"]
    assert len(report["copy_reader_losses"]) == 60
    assert report["cache"]["split"] == "train" and report["validation_cache"]["split"] == "dev"
    assert report["cache_sha256"] != report["validation_sha256"]
    for arm, rec in report["arms"].items():
        assert rec["shared_init_sha256"] == report["shared_init_sha256"]
        assert rec["frozen_projections_immutable"] and rec["gradients_finite"]
        assert len(rec["train"]) == 3 and all(math.isfinite(x["grad_norm"]) for x in rec["train"])
        assert rec["train"][0]["lambda_sparse"] == _sparse_weight(args, arm, 1)
        assert rec["presentation_order_sha256"] == report["presentation_order_sha256"]
        pair, crossed = rec["eval_4k"], rec["crossed_4k"]
        assert pair["prefix_kv_immutable"] and crossed["prefix_kv_immutable"]
        assert set(pair["cuts"]) == {"M_I", "M_B", "M_D", "M_F"}
        assert pair["cuts"]["M_F"]["accuracy"] == pair["route_unrelated"]
        assert rec["balanced_routing_4k"]["denominator"] == 8
        if arm in ("query_blind", "c0_static"):
            assert all(x["qdiv"] == 0. for x in rec["train"])
        if arm == "query_blind":
            assert pair["p_nat_eq_p_unrel_rate"] == crossed["p0_eq_p1_eq_p2_rate"] == 1.
            assert rec["steps_below_ln2"] == 0 and rec["balanced_routing_4k"]["accuracy"] <= .5
        if arm == "c0_static":
            assert pair["mean_alpha"] == 0. and all(x["sp_loss"] == 0. for x in rec["train"])
            assert all(pair[p + "_genuine_donor_redirect"] == 0. for p in ("route", "copy_gen", "frozen_gen"))
    for row in rows:
        assert row["split"] == "dev"
        if row["kind"] == "pair":
            assert row["p_swap"] == row["p_nat"][::-1]
            assert row["prefix_sha256"] != row["fresh_prefix_sha256"]
        else:
            assert len(row["p_nat"]) == 4 and all(len(pred) == 3 for pred in row["p_nat"])
    print("PASS shared initialization, frozen projections, finite gradients, blind/static controls, KV and JSONL SHA-256")
    return report


def main(argv=None):
    args = _arguments(argv)
    threads = torch.get_num_threads()
    try:
        if args.self_test or args.device == "cpu" and args.model_path == "tiny":
            torch.set_num_threads(1)
        if args.self_test:
            with tempfile.TemporaryDirectory() as temp:
                return _self_test(args.out_json or Path(temp) / "self_test.json")
        return _execute(args)
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    main()
