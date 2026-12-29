"""Train and independently evaluate CausalKVBind-W16 on a frozen Qwen2 backbone.

Offline example: python -m remapkv.regime2.kvbind_runner --preset smoke
    --mode train_and_eval --ckpt-dir /tmp/kvbind --out-json /tmp/smoke.json

Use a separate checkpoint directory per phase and seed. Only eval can open a
sealed panel. Custom evaluations must explicitly supply all four panel counts.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
import fcntl
from functools import lru_cache, partial
import gzip
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import tempfile
import time
from types import SimpleNamespace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from remapkv.regime2 import nope_router_runner as stage
from remapkv.regime2 import stage0a_benchmark as bench
from remapkv.regime2.kvbind_router import (
    ALL_ARMS, PRIMARY_ARMS, KVBindRouter, arm_diagnostics, copy_shared_init,
    param_count_breakdown, shared_init_sha256, state_accounting,
)
from remapkv.regime2.rope_adapter import RopeAdapter
from remapkv.regime2.stage0a_runner import MODEL_PATH, PRODUCTION_ARCHITECTURE, _ids, _load, _worlds


ROOT = Path(__file__).resolve().parents[2]
FROZEN_FILE_SHA256 = {
    "remapkv/core.py": "11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76",
    "remapkv/phase2_benchmark.py": "c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98",
    "remapkv/regime2/rope_adapter.py": "a806360fac1b2e386d20c93296e8a0383fc29210950eff8ec9a44d87c3a70215",
    "remapkv/regime2/stage0a_benchmark.py": "c2ac3348fbaa227cf96cbc0c90f7dd5aa570af3969a4404589d0f08d45658c18",
    "remapkv/regime2/stage0a_runner.py": "56e7a96fce7ac452b26a1acb6b677aad6ac1649b5eabf0d0d6e3bcc24a5704f6",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_frozen_files():
    try:
        live = {name: _sha((ROOT / name).read_bytes()) for name in FROZEN_FILE_SHA256}
    except OSError as exc:
        raise RuntimeError("missing or unreadable frozen file") from exc
    for name, digest in live.items():
        if digest != FROZEN_FILE_SHA256[name]:
            raise RuntimeError(f"frozen file SHA-256 mismatch: {name}")
    return live


def _implementation_sha256():
    # Bind training, resume, scoring and analysis to one implementation.
    files = ("nope_router.py", "nope_router_runner.py", "kvbind_router.py",
             "kvbind_runner.py", "kvbind_eval_gates.py")
    return {name: _sha(Path(__file__).with_name(name).read_bytes()) for name in files}


def phase_namespace_seed(phase, seed, namespace):
    raw = hashlib.sha256(f"kvbind_v1/{phase}/{seed}/{namespace}".encode()).digest()
    return int.from_bytes(raw[:8], "big") >> 1


_ROUTER = dict(window=16, d_bind=32, d_state=64, n_slots=8, chunk_size=128, init_bias=-3.5,
               gdn_decay_bias=9.5, slot_init_scale=8., score_mode="lse")
_RECIPE = dict(lr=.001, lr_warmup_steps=50, lambda_sparse=.12, sparse_warmup_steps=150,
               sparse_ramp_steps=450, anti_extinct=.5, target_alpha_min=.002,
               anti_flood=1., target_alpha_max=.08, lambda_qdiv=1.)
_FULL = dict(seq_len=4096, n_cache=800, train_mix="mixed", steps=1200, batch_size=2,
             val_pairs=16, val_crossed=8, copy_steps=60)
_SMALL = dict(seq_len=512, n_cache=4, train_mix="mixed", steps=2, batch_size=1,
              val_pairs=1, val_crossed=1, copy_steps=1)
_COUNTS = ("eval_pairs", "crossed_pairs", "eval_16k_pairs", "crossed_16k_pairs")
_PHASES = dict(custom="stageC_dev", smoke="smoke", stageC="stageC_dev",
               stageC_exch_only="stageC_exch_only", stageC_mech="stageC_mech",
               stageD_train="stageD_test", stageD_eval="stageD_test")


def _preset(name):
    if name == "custom":
        return {}
    if name == "smoke":
        return dict(zip(_COUNTS, (1, 1, 0, 0)), split="dev")
    counts = (128, 64, 64, 32)
    if name == "stageD_eval":
        counts = (256, 128, 128, 64)
    elif name == "stageD_train":
        counts = (0, 0, 0, 0)
    diagnostics = name in ("stageC", "stageD_eval")
    config = dict(**_FULL, **_RECIPE, **_ROUTER, **dict(zip(_COUNTS, counts)),
                  split="test" if name == "stageD_eval" else "dev", arms=PRIMARY_ARMS,
                  eval_checkpoints="final,best" if name == "stageC" else "final",
                  gdn_decay_clamps=diagnostics, reader_diagnostics=diagnostics)
    if name == "stageC_exch_only":
        config.update(arms=("a4_wy",), train_mix="exchangeable", val_crossed=0)
    elif name == "stageC_mech":
        config.update(arms=("a4_wy", "a4_additive"))
    elif name.startswith("stageD"):
        config.update(mode=name.split("_")[1], calibrate_length_reader=False)
    return config


def _arguments(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--preset", choices=_PHASES, default="custom")
    ap.add_argument("--mode", choices=("train", "eval", "train_and_eval"))
    ap.add_argument("--phase")
    ap.add_argument("--split", choices=("dev", "test"))
    ap.add_argument("--unlock-sealed-test", action="store_true")
    ap.add_argument("--confirmation-manifest", type=Path)
    ap.add_argument("--model-path")
    ap.add_argument("--device")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path)
    ap.add_argument("--cache-dir", type=lambda s: None if s in ("", "None") else Path(s))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--arms", type=lambda s: tuple(a.strip() for a in s.split(",")))
    ap.add_argument("--eval-checkpoints", choices=("final", "final,best"))
    ap.add_argument("--train-mix", choices=("exchangeable", "mixed", "crossed"))
    ap.add_argument("--score-mode", choices=("lse", "amax"))
    ap.add_argument("--grad-checkpoint", action="store_true")
    for name in ("gdn-decay-clamps", "reader-diagnostics", "calibrate-length-reader"):
        ap.add_argument("--" + name, action=argparse.BooleanOptionalAction)
    for name, value in {**_ROUTER, **_RECIPE, **_FULL, **dict.fromkeys(_COUNTS, 0)}.items():
        if not isinstance(value, str):
            ap.add_argument("--" + name.replace("_", "-"), type=type(value))
    args = ap.parse_args(argv)
    preset = args.preset
    locked = preset not in ("custom", "smoke")
    for name, required in _preset(preset).items():
        given = getattr(args, name)
        if given is None:
            setattr(args, name, required)
        elif given != required and (locked or name == "split"):
            ap.error(f"{preset} requires {name}={required}")
    args.mode = args.mode or "train_and_eval"
    args.split = args.split or "dev"
    if args.split == "test" and preset != "stageD_eval":
        ap.error("--split test requires --preset stageD_eval")
    if preset == "stageD_eval" and args.confirmation_manifest is None:
        ap.error("stageD_eval requires --confirmation-manifest")
    if args.confirmation_manifest is not None and args.confirmation_manifest.resolve() in (
            args.out_json.resolve(), args.out_json.with_name(args.out_json.stem + "_examples.jsonl.gz").resolve()):
        ap.error("output cannot overwrite --confirmation-manifest")
    if args.split == "test" and (args.mode != "eval" or not args.unlock_sealed_test):
        ap.error("test requires --mode eval and --unlock-sealed-test")
    if args.mode == "eval" and (not args.ckpt_dir or args.resume):
        ap.error("eval requires --ckpt-dir and cannot resume training")
    if args.ckpt_dir is None:
        args.ckpt_dir = args.out_json.with_name(args.out_json.stem + "_checkpoints")
    if args.out_json.resolve() == (args.ckpt_dir / "train_manifest.json").resolve() or args.out_json.suffix == ".pt":
        ap.error("--out-json must be separate from the checkpoints")

    # An evaluation may omit training knobs. Explicit mismatches are checked
    # against the training manifest again before any reporting document opens.
    manifest = args.ckpt_dir / "train_manifest.json"
    if args.mode == "eval" and not locked and manifest.is_file():
        stored = json.loads(manifest.read_bytes())["training_settings"]
        for name in (*_FULL, *_ROUTER, *_RECIPE, "seed", "model_path", "phase", "arms"):
            if getattr(args, name) is None:
                setattr(args, name, tuple(stored[name]) if name == "arms" else stored[name])
    if args.phase is None:
        args.phase = _PHASES[preset]
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", args.phase):
        ap.error("expected a nonempty phase slug")
    if locked and args.phase != _PHASES[preset]:
        ap.error(f"{preset} requires --phase {_PHASES[preset]}")
    allowed = range(91, 96) if preset.startswith("stageD") else range(82, 85)
    if args.seed is None:
        args.seed = allowed.start if locked else 0
    if locked and args.seed not in allowed:
        ap.error(f"{preset} requires seeds {allowed.start} through {allowed.stop - 1}")
    args.model_path = args.model_path or (MODEL_PATH if locked else "tiny")
    tiny = args.model_path == "tiny"
    args.device = args.device or ("cpu" if tiny else "cuda")
    defaults = dict(**_ROUTER, **_RECIPE, **(_SMALL if tiny else _FULL), arms=PRIMARY_ARMS,
                    eval_checkpoints="final", gdn_decay_clamps=False, reader_diagnostics=False,
                    calibrate_length_reader=False)
    for name, default in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, default)
    if not args.arms or len(set(args.arms)) != len(args.arms) or set(args.arms) - set(ALL_ARMS):
        ap.error("expected a unique comma-separated subset of " + ", ".join(ALL_ARMS))
    if args.split == "test" and args.eval_checkpoints != "final":
        ap.error("sealed evaluation is final-only")
    if args.calibrate_length_reader and (args.split == "test" or args.phase == "stageD_test"
                                         or "a4_wy" not in args.arms):
        ap.error("length calibration is a development-only a4_wy diagnostic")
    for name in _COUNTS:
        count = getattr(args, name)
        if count is None and args.mode == "train":
            setattr(args, name, 0)
        elif count is None or count < 0:
            ap.error(f"explicit nonnegative {name} required for evaluation")
    if args.mode != "train" and not any(getattr(args, name) for name in _COUNTS):
        ap.error("evaluation needs at least one document")
    if (min(args.seq_len, args.n_cache, args.batch_size, args.val_pairs, args.window, args.d_bind,
            args.d_state, args.n_slots, args.chunk_size, args.lr, args.slot_init_scale) <= 0
            or min(args.steps, args.val_crossed, args.copy_steps, args.lr_warmup_steps,
                   args.sparse_warmup_steps, args.sparse_ramp_steps, args.lambda_sparse,
                   args.lambda_qdiv, args.anti_extinct, args.anti_flood) < 0
            or not 0 <= args.target_alpha_min <= args.target_alpha_max <= 1
            or not all(math.isfinite(v) for v in vars(args).values() if isinstance(v, float))
            or args.seq_len >= 16384):
        ap.error("invalid training schedule, dimensions, or counts (16K is transfer only)")
    args.protocol = "exchangeable"
    args.reader_mode = "copy"
    return args


@contextmanager
def _atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        yield tmp
        os.replace(tmp, path)


def _json(path, data):
    with _atomic(path) as tmp:
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


# Independent copies of the pilot's packed feature contract. The immutable
# Stage 0A and NoPE helpers own the actual redacted/neutral backbone prefills.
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
    def inputs(self, backbone):
        device = backbone.device
        writer = self.writer_h12.to(device).expand(self.writer_ids.size(0), -1, -1).clone()
        for page, patch in zip(self.excluded_pages, self.page_h12, strict=True):
            size = patch.size(1)
            writer[1:, page * size:(page + 1) * size] = patch.to(device)
        embed = backbone.get_input_embeddings()
        writer = torch.cat((writer, embed(self.writer_ids.to(device))), -1)
        questions = tuple(torch.cat((q.to(device), embed(ids.to(device))), -1)
                          for q, ids in zip(self.question_h12, self.question_ids, strict=True))
        archive = torch.cat((self.archive_h12.to(device), embed(self.archive_ids.to(device))), -1)
        return writer, archive, questions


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


def _model_weight_sha256(model_path):
    """Bind the cache to file contents, independent of the model's location."""
    root = Path(model_path)
    if str(model_path) == "tiny" or not root.is_dir():
        return "tiny"
    metadata = ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors.index.json")
    weights = [p for pattern in ("*.safetensors", "pytorch_model*.bin")
               for p in root.rglob(pattern) if p.is_file()]
    if not weights:
        raise RuntimeError(f"no model weight files in {root}")
    files = weights + [root / name for name in metadata if (root / name).is_file()]
    entries = []
    for path in files:
        with path.open("rb") as f:
            size = os.fstat(f.fileno()).st_size
            if hasattr(hashlib, "file_digest"):
                digest = hashlib.file_digest(f, "sha256")
            else:  # Python 3.10
                digest = hashlib.sha256()
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(block)
        entries.append((path.relative_to(root).as_posix(), size, digest.hexdigest()))
    return stage._sha(sorted(entries))


def _cache_key(args, tok):
    root = Path(args.model_path)
    files = ("config.json", "model.safetensors.index.json", "tokenizer_config.json")
    revision = "tiny"
    if root.is_dir():
        revision = _sha(b"".join((root / f).read_bytes() for f in files if (root / f).is_file()))
    tokenizer = (tok.backend_tokenizer.to_str() if hasattr(tok, "backend_tokenizer")
                 else tok.get_vocab() if hasattr(tok, "get_vocab") else tok._ids)
    generator = _sha(Path(bench.__file__).read_bytes() + Path(stage.__file__).read_bytes())
    source = "".join(inspect.getsource(fn) for fn in (_writer_ids, _archive_ids, _prefill, Item.inputs, _inputs))
    fields = ("model_path", "phase", "seed", "seq_len", "n_cache", "train_mix", "val_pairs", "val_crossed")
    return dict({k: getattr(args, k) for k in fields}, model_revision_sha256=revision,
                model_weight_sha256=_model_weight_sha256(args.model_path),
                tokenizer_sha256=stage._sha(tokenizer), generator_sha256=generator,
                feature_builder_sha256=_sha(("v1/0000/XXXX" + source).encode()))


def _build_cache(args, reader, tok, seeds, *, train):
    split, ns = ("train", "cache") if train else ("dev", "validation")
    seed = random.Random(seeds[ns]).getrandbits(63)
    if train:
        pairs = {"exchangeable": args.n_cache, "mixed": args.n_cache // 2, "crossed": 0}[args.train_mix]
        crossed = args.n_cache - pairs
    else:
        pairs, crossed = args.val_pairs, args.val_crossed
    data, manifest, seen = [], [], set()
    print(f"Building {split} features: {pairs} pairs + {crossed} crossed", flush=True)
    for make, count in ((stage.make_exchangeable_pair, pairs), (stage.make_crossed_quartet, crossed)):
        for index in range(count):
            doc = make(tok, args.seq_len, split, seed, index=index, page_size=reader.page_size,
                       local_window=reader.local_window)
            host, item = _prefill(reader, tok, doc, cache=True, train=train)
            del host
            worlds = _worlds(doc) if isinstance(doc, bench.Pair) else doc.worlds
            if train:
                worlds = (worlds[0], worlds[-1])
            identity = stage._sha([w.prefix_ids for w in worlds])
            if identity in seen:
                raise AssertionError("duplicate cache document")
            seen.add(identity)
            manifest.append((index, split, identity, item.gold_pages, item.excluded_pages))
            data.append(item)
            if len(data) % 50 == 0:
                print(f"{split} prefill {len(data)}/{pairs + crossed}", flush=True)
    return data, stage._sha(manifest), dict(split=split, seed=seed, exchangeable=pairs, crossed=crossed)


def _cache(args, reader, tok, seeds, report):
    key = report["cache_key"]
    report.update(cache_key_sha256=stage._sha(key), cache_hit=False)
    report.pop("cache_file", None)

    def build():
        train, report["cache_sha256"], report["cache"] = _build_cache(args, reader, tok, seeds, train=True)
        val, report["validation_sha256"], report["validation_cache"] = _build_cache(
            args, reader, tok, seeds, train=False)
        report.update(cache_features_sha256=_features_sha256(train),
                      validation_features_sha256=_features_sha256(val))
        return train, val

    if args.cache_dir is None:
        return build()
    path = args.cache_dir / f"cache_{report['cache_key_sha256']}.pt"
    report["cache_file"] = str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            train, val = build()
            meta = {k: report[k] for k in ("cache_sha256", "validation_sha256", "cache", "validation_cache",
                                           "cache_features_sha256", "validation_features_sha256")}
            with _atomic(path) as tmp:
                torch.save(dict(format=1, key=key, metadata=meta, digest=stage._sha([key, meta]),
                                train=list(map(vars, train)), val=list(map(vars, val))), tmp)
            return train, val
        payload = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    meta = payload["metadata"]
    if (payload.get("format") != 1 or key != payload.get("key")
            or payload.get("digest") != stage._sha([key, meta])):
        raise ValueError(f"wrong cache key or manifest digest in {path}")
    train, val = ([Item(**entry) for entry in payload[name]] for name in ("train", "val"))
    if (len(train) != args.n_cache or len(val) != args.val_pairs + args.val_crossed
            or meta["cache"]["split"] != "train" or meta["validation_cache"]["split"] != "dev"
            or _features_sha256(train) != meta["cache_features_sha256"]
            or _features_sha256(val) != meta["validation_features_sha256"]):
        raise ValueError(f"cache feature digest or split mismatch in {path}")
    report.update(meta, cache_hit=True)
    print(f"Verified cache {path}", flush=True)
    return train, val


def _quantiles(data, probabilities):
    """Interpolate sorted CPU doubles without torch.quantile's 2**24 limit."""
    ordered = data.sort().values
    n = ordered.numel()
    result = []
    for p in probabilities:
        idx = p * (n - 1)
        lo = math.floor(idx)
        hi = min(n - 1, lo + 1)
        lower, upper = ordered[lo].item(), ordered[hi].item()
        result.append(lower + (idx - lo) * (upper - lower))
    return result


def _gamma_stats(tensors):
    gamma = torch.cat([t.detach().cpu().reshape(-1) for t in tensors]).double()
    quantiles = _quantiles(gamma, (.05, .25, .50, .75, .95))
    return dict(zip(("q05", "q25", "q50", "q75", "q95"), quantiles),
                mean=gamma.mean().item(), min=gamma.min().item(), max=gamma.max().item(),
                sat_one_frac=(gamma >= 1. - 1e-6).sum().item() / gamma.numel(),
                decay_floor_hit_frac=(gamma < 1e-6).sum().item() / gamma.numel())


def _distribution(values):
    data = torch.as_tensor(values, dtype=torch.float64, device="cpu").reshape(-1)
    q10, median, q90 = _quantiles(data, (.1, .5, .9))
    return dict(n=data.numel(), mean=data.mean().item(), median=median, q10=q10, q90=q90,
                min=data.min().item(), max=data.max().item())


def _decay_intervals(doc, gamma):
    """One D and R per world, using zero-based half-open token intervals."""
    size, length = doc.page_size, gamma.size(-1)
    spans = {}
    if isinstance(doc, bench.Pair):
        c = doc.control_doc
        init_page, initial, directive = c.init_page, c.initial_span[1], c.directive_end
    else:
        init_page = doc.init_page
        first, last = sorted(doc.directive_pages)
        initial, directive = (init_page + 1) * size, (last + 1) * size
        spans["upd1_to_upd2"] = ((first + 1) * size, last * size)
    after_archive = (max(doc.payload_positions) // size + 1) * size
    if after_archive < init_page * size:
        spans["filler_pre_init"] = (after_archive, init_page * size)
    spans.update(init_to_query=(initial, length), directive_to_query=(directive, length),
                 filler_post_dir=(directive, length))
    costs = -gamma.double().clamp_min(1e-12).log()
    intervals = {}
    for name, (start, stop) in spans.items():
        d = costs[:, start:stop].sum(-1)
        intervals[name] = dict(span=[start, stop], D=d.tolist(), R=(-d).exp().tolist())
    return intervals


def _decay_summary(rows, gamma):
    spans = [row["decay_intervals"] for row in rows]
    names = sorted(set().union(*spans))
    intervals = {name: {field: _distribution([v for s in spans if name in s for v in s[name][field]])
                        for field in ("D", "R")} for name in names}
    return dict(gamma=_gamma_stats(gamma), intervals=intervals)


def _inputs(reader, item):
    return item.inputs(reader.backbone)


def _score(router, size, inputs, excluded, decay_override=None):
    writer, archive, questions = inputs
    states, alphas = router.build_state(writer, decay_override=decay_override)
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
def _validate(router, reader, val, gamma):
    router.eval()
    pairs, crossed, totals = [], [], []
    for item in val:
        query_ce, am, _, logits, gold = _forward(router, reader, item)
        if router.last_decay_tensor is not None:
            gamma.append(router.last_decay_tensor)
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
    ce_x, both, all3 = torch.stack(crossed).double().mean(0).tolist() if crossed else (None,) * 3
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
    draws, history, checks, decay_history = [], [], [], []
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
        selection_step = step % 250 == 0 or step == args.steps or step == 1200
        if selection_step or (step == 50 and router.arm == "a2_gdn"):
            gamma = []
            validation = _validate(router, reader, val, gamma)
            if gamma:
                decay_history.append(dict(step=step, **_gamma_stats(gamma)))
            if not selection_step:
                continue  # Decay measurement must not change diagnostic model selection.
            result = dict(step=step, **validation, sha256=stage._weights_sha(router))
            checks.append(result)
            score = (result["val_joint4"] + (result["val_crossed_all3"] or 0.), -result["val_ce"])
            if best_score is None or score > best_score:
                best_score, best = score, result
                best_weights = {k: v.detach().cpu().clone() for k, v in router.state_dict().items()}
            print(f"{router.arm:12} step {step:4d} val_ce={result['val_ce']:.5f} "
                  f"J4={result['val_joint4']:.4f} all3={result['val_crossed_all3']}", flush=True)

    distinct = sum(n > 0 for n in usage)
    if max(usage) - min(usage) > 1 or distinct != min(len(cache), args.steps * args.batch_size):
        raise AssertionError("cache epoch violated without-replacement sampling")
    return dict(cache_usage_min=min(usage), cache_usage_max=max(usage), cache_distinct_count=distinct,
                presentation_order_sha256=stage._sha(draws), cache_usage_distinct_count=distinct,
                ma100_ce=statistics.fmean(recent) if recent else None, train=history, validation=checks,
                final=dict(checks[-1]), best=dict(best, diagnostic_only=True), decay_history=decay_history,
                gradients_finite=all(math.isfinite(x["grad_norm"]) for x in history)), best_weights


def _tensor_sha(weights):
    # Same canonical order as stage._weights_sha, independent of torch.save.
    digest = hashlib.sha256()
    for name, value in sorted(weights.items()):
        digest.update(name.encode())
        digest.update(value.contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def _save_weights(directory, name, weights):
    path = directory / (name + ".pt")
    cpu = {k: t.detach().cpu() for k, t in weights.items()}
    with _atomic(path) as tmp:
        torch.save(cpu, tmp)
    return dict(file=path.name, file_sha256=_sha(path.read_bytes()), sha256=_tensor_sha(cpu))


def _read_weights(directory, entry):
    path = directory / entry["file"]
    if path.parent != directory or not path.is_file() or _sha(path.read_bytes()) != entry["file_sha256"]:
        raise RuntimeError(f"checkpoint file SHA-256 mismatch or missing: {path}")
    weights = torch.load(path, weights_only=True, map_location="cpu")
    if _tensor_sha(weights) != entry["sha256"]:
        raise RuntimeError(f"checkpoint tensor SHA-256 mismatch: {path}")
    return weights


def _new_router(args, reader, arm):
    hp = {k: getattr(args, k) for k in _ROUTER}
    torch.manual_seed(phase_namespace_seed(args.phase, args.seed, "init/" + arm))
    return KVBindRouter(reader.backbone.config.hidden_size, arm=arm, grad_checkpoint=args.grad_checkpoint, **hp)


def _new_copy(reader, options):
    adapter = RopeAdapter(reader.backbone, "attuner_qlora", **options,
                          gradient_checkpointing=reader.backbone.device.type == "cuda")
    if adapter.adapters.writer is not None:
        raise AssertionError("copy adapter must be stateless")
    return adapter


def _teacher(reader, host, q, answer, page, excluded):
    prompt = _ids(q + answer[:-1], host.writer_hidden.device)
    out = reader(host, prompt, logits_to_keep=4, **stage._access(reader, host, page, excluded))
    if not stage._check_pages(out, page, reader):
        raise AssertionError("teacher-forced reader did not receive its single gold page")
    return out.logits[0].float()


def _calibrate(args, reader, tok, options, seed, lengths):
    """Match the stateless pilot recipe. Always train on independent train documents."""
    rng = random.Random(seed)
    torch.manual_seed(rng.getrandbits(63))
    adapter = _new_copy(reader, options).train()
    opt = torch.optim.AdamW(adapter.adapters.parameters(), lr=5e-4)
    losses = []
    data_seed = rng.getrandbits(63)
    for step, length in enumerate(lengths):
        pair = stage._pair(args, reader, tok, length, "train", data_seed, step)
        host = stage._neutral_host(reader, tok, pair)
        opt.zero_grad(set_to_none=True)
        loss = 0.
        with stage._audit(host):
            for w in _worlds(pair):
                for q, ans, page in ((w.question_ids, w.answer_ids, w.gold_page),
                                     (w.unrelated_question_ids, w.unrelated_answer_ids, w.unrelated_gold_page)):
                    logits = _teacher(adapter, host, q, ans, page, (w.directive_page, w.init_page))
                    ce = F.cross_entropy(logits, _ids(ans, logits.device)[0])
                    (ce / 4).backward()
                    loss += ce.item() / 4
            nn.utils.clip_grad_norm_(adapter.adapters.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        losses.append(loss)
        if (step + 1) % 10 == 0 or step + 1 == len(lengths):
            print(f"Copy calibration {step + 1}/{len(lengths)} length={length} CE={loss:.5f}", flush=True)
        del host
    return adapter.eval().requires_grad_(False), losses


def _training_settings(args):
    fields = (*_FULL, *_RECIPE, *_ROUTER, "phase", "seed", "model_path")
    settings = {name: getattr(args, name) for name in fields}
    if args.preset in ("stageD_train", "stageD_eval"):
        # Preserve the training-only split, zero panels and disabled diagnostics
        # even when reconstructing this contract during sealed evaluation.
        train = _preset("stageD_train") if args.preset == "stageD_eval" else vars(args)
        for key in (*_COUNTS, "mode", "split", "eval_checkpoints", "gdn_decay_clamps",
                    "reader_diagnostics", "calibrate_length_reader"):
            settings[key] = train[key]
    return dict(settings, arms=list(args.arms),
                preset="stageD_train" if args.preset == "stageD_eval" else args.preset)


def _check_manifest(args, report, cache_key, frozen):
    settings = _training_settings(args)
    stored = report["training_settings"]
    if args.mode == "eval" and args.preset != "stageD_eval":
        if not set(args.arms).issubset(stored["arms"]):
            raise RuntimeError("requested arm was not trained")
        settings["arms"] = stored["arms"]
    if report["implementation_sha256"] != _implementation_sha256():
        raise RuntimeError("training, evaluation or analysis source changed since checkpoint creation")
    if report.get("model_weight_sha256") != cache_key["model_weight_sha256"]:
        raise RuntimeError("model weight SHA-256 differs from manifest")
    if (settings != stored or cache_key != report["cache_key"] or frozen != report["frozen_files_sha256"]
            or report["cache_key_sha256"] != stage._sha(cache_key)):
        raise RuntimeError("training configuration, cache key or frozen assets differ from manifest")
    if not {"shared_init", "copy_reader"}.issubset(report["artifacts"]):
        raise RuntimeError("incomplete shared initialization or copy reader metadata")
    if report["copy_reader_lengths"] != [args.seq_len] * args.copy_steps:
        raise RuntimeError("primary copy calibration schedule changed")
    if args.calibrate_length_reader and report.get("length_calibrated_copy_reader_lengths") != (
            [4096] * 30 + [16384] * 30):
        raise RuntimeError("missing or incorrect length calibration schedule")
    for name, entry in report["artifacts"].items():
        if (name + ".pt" != entry["file"] or entry["sha256"] != report[name + "_sha256"]
                or entry["file_sha256"] != report[name + "_file_sha256"]):
            raise RuntimeError(f"checkpoint metadata mismatch: {name}")
    for arm, record in report["arms"].items():
        if (record["final"]["step"] != args.steps or record["final"]["file"] != f"arm_{arm}_final.pt"
                or record["final"]["sha256"] != record["validation"][-1]["sha256"]
                or record["gradients_finite"] is not True or record["frozen_projections_immutable"] is not True
                or record["shared_init_sha256"] != report["shared_init_sha256"]
                or record["presentation_order_sha256"] != report["presentation_order_sha256"]):
            raise RuntimeError(f"invalid final checkpoint for {arm}")
        best = record["best"]
        if best["step"] == args.steps:
            if any(best[k] != record["final"][k] for k in ("file", "file_sha256", "sha256")):
                raise RuntimeError(f"inconsistent best checkpoint for {arm}")
        elif best["file"] != f"arm_{arm}_best.pt":
            raise RuntimeError(f"wrong best checkpoint file for {arm}")


def _train_all(args, reader, tok, options, seeds, cache_key, frozen):
    directory = args.ckpt_dir
    path = directory / "train_manifest.json"
    torch.manual_seed(seeds["master_init"])
    master = KVBindRouter(reader.backbone.config.hidden_size, **{k: getattr(args, k) for k in _ROUTER})
    if path.exists():
        if not args.resume:
            raise RuntimeError("checkpoint manifest exists, use --resume or a new --ckpt-dir")
        report = json.loads(path.read_bytes())
        _check_manifest(args, report, cache_key, frozen)
        if (args.calibrate_length_reader != ("length_calibrated_copy_reader" in report["artifacts"])
                or shared_init_sha256(master) != report["shared_init_sha256"]):
            raise RuntimeError("resume settings differ from the saved initialization")
        for entry in report["artifacts"].values():
            _read_weights(directory, entry)
        for arm, record in report["arms"].items():
            for ck in {"final", "best"}:
                _read_weights(directory, record[ck])
            print(f"Verified completed arm {arm}, skipping", flush=True)
        if set(report["arms"]) == set(args.arms):
            return report
    else:
        report = dict(training_settings=_training_settings(args), cache_key=cache_key,
                      model_weight_sha256=cache_key["model_weight_sha256"],
                      implementation_sha256=_implementation_sha256(),
                      frozen_files_sha256=frozen, artifacts={}, arms={},
                      checkpoint_selection=["val_joint4 + val_crossed_all3" if args.val_crossed else "val_joint4",
                                            "-val_ce"])
        report["artifacts"]["shared_init"] = _save_weights(directory, "shared_init", master.state_dict())
        schedules = {"copy_reader": [args.seq_len] * args.copy_steps}
        if args.calibrate_length_reader:
            schedules["length_calibrated_copy_reader"] = [4096] * 30 + [16384] * 30
        for name, lengths in schedules.items():
            adapter, losses = _calibrate(args, reader, tok, options, seeds[name], lengths)
            report["artifacts"][name] = _save_weights(directory, name, adapter.adapters.state_dict())
            report[name + "_losses"] = losses
            report[name + "_lengths"] = lengths
        for name, entry in report["artifacts"].items():
            report[name + "_sha256"] = entry["sha256"]
            report[name + "_file_sha256"] = entry["file_sha256"]

    digests = ("cache_sha256", "validation_sha256", "cache_features_sha256", "validation_features_sha256")
    old_cache = {k: report[k] for k in digests} if path.exists() else {}
    cache, val = _cache(args, reader, tok, seeds, report)
    if any(report[k] != old for k, old in old_cache.items()):
        raise RuntimeError("resume cache changed")
    _json(path, report)
    shared_count = sum(p.numel() for p in master.parameters())
    for arm in args.arms:
        if arm in report["arms"]:
            continue
        router = _new_router(args, reader, arm)
        copy_shared_init(master, router)
        if shared_init_sha256(router) != report["shared_init_sha256"]:
            raise AssertionError(f"shared initialization changed for {arm}")
        device = reader.backbone.device
        router.to(device)
        print(f"Training {arm} on {len(cache)} documents", flush=True)
        start = stage._clock(device)
        record, best = _train(args, router, reader, cache, val, seeds["train_order"])
        trainable = sum(p.numel() for p in router.parameters() if p.requires_grad)
        inactive = 0 if arm == "c0_static" else router.static_q.weight.numel()
        record.update(train_sec=stage._clock(device) - start, shared_init_sha256=report["shared_init_sha256"],
                      param_count=param_count_breakdown(router, shared_count), state_accounting=state_accounting(router),
                      trainable_params=trainable, effective_trainable_params=trainable - inactive,
                      arm_diagnostics=arm_diagnostics(router))
        for name in ("W_ent", "W_addr"):
            param = getattr(router, name).weight
            original = getattr(master, name).weight
            if (param.requires_grad or not torch.equal(original, param.cpu())
                    or not torch.equal(original, best[name + ".weight"])):
                raise AssertionError(f"frozen projection {name} changed in {arm}")
        record["frozen_projections_immutable"] = True
        order = record["presentation_order_sha256"]
        if report.setdefault("presentation_order_sha256", order) != order:
            raise AssertionError("training presentation order differed between arms")
        final = _save_weights(directory, f"arm_{arm}_final", router.state_dict())
        selected = final
        if record["best"]["step"] != args.steps:
            selected = _save_weights(directory, f"arm_{arm}_best", best)
        for checkpoint, entry in (("final", final), ("best", selected)):
            if entry["sha256"] != record[checkpoint]["sha256"]:
                raise AssertionError("validation checkpoint changed before save")
            record[checkpoint].update(entry)
        report["arms"][arm] = record
        _json(path, report)
    return report


def _digit_candidates(tok):
    def single(text):
        ids = bench._encode(tok, text)
        return ids[0] if len(ids) == 1 and tok.decode(ids) == text else None

    digits = [single(str(i)) for i in range(10)]
    if None in digits or len(set(digits)) != 10:
        raise ValueError("reader requires distinct single-token digits")
    eos = {getattr(tok, "eos_token_id", None), single("<|im_end|>")} - {None}
    punct = {single(s) for s in (".", ",", "\n", ":", ";", " ", "!", "?", "-\n", ".\n")} - {None}
    return {"eos": sorted(eos), "punct": sorted(punct), "top_other_digit": digits}


def _gold_requests(doc, tok):
    if isinstance(doc, bench.Pair):
        for w in _worlds(doc):
            yield w.entity, w.question_ids, w.gold_page, w.answer_ids
            yield w.unrelated_entity, w.unrelated_question_ids, w.unrelated_gold_page, w.unrelated_answer_ids
    else:
        for w in doc.worlds:
            for name, q, page, ans in zip(w.entities, w.question_ids, w.gold_pages, w.answers, strict=True):
                yield name, q, page, bench._encode(tok, ans)


def _inspect_reader(requests, reader, endpoint, doc, tok, host, digest, excluded, decode, candidates):
    base = doc.control_doc if isinstance(doc, bench.Pair) else doc.worlds[0]
    positions = {base.prefix_ids[p:p+4]: p for p in doc.payload_positions}
    remote = stage._remote(reader, host.writer_hidden.size(1))
    for entity, q, page, ans in _gold_requests(doc, tok):
        key = digest, entity, page
        if key in requests:
            if requests[key]["answer_ids"] != ans:
                raise AssertionError("conflicting gold labels for one reader request")
            continue
        logits = _teacher(reader, host, q, ans, page, excluded)
        probs = logits.softmax(-1)[range(4), list(ans)].tolist()
        margins = {}
        for name, ids in candidates.items():
            others = [i for i in ids if i != ans[3]]
            margins["digit4_margin_vs_" + name] = (
                (logits[3, ans[3]] - logits[3, others].max()).item() if others else None)
        pred = decode(endpoint, "natural", q, page)
        wrong = next((j for j, (x, y) in enumerate(zip(pred, ans, strict=True), 1) if x != y), None)
        requests[key] = dict(prefix_sha256=digest, entity=entity, gold_page=page, n_remote=remote,
                             query_distance_pages=remote - page, gold_position=positions.get(ans),
                             answer_ids=ans, generated_ids=pred, forced_gold_exact=pred == ans,
                             first_wrong_digit=wrong, digit_probs=probs, **margins)


def _reader_summary(requests, length):
    rows = list(requests.values())

    def aggregate(group):
        errors = Counter(r["first_wrong_digit"] for r in group if not r["forced_gold_exact"])
        total = len(group)
        result = dict(n=total, errors=sum(errors.values()),
                      first_wrong_digit={str(j): errors[j] for j in range(1, 5)},
                      forced_gold_accuracy=1 - sum(errors.values()) / total if total else None,
                      mean_digit_probs=[statistics.fmean(r["digit_probs"][j] for r in group)
                                        if total else None for j in range(4)])
        for name in ("eos", "punct", "top_other_digit"):
            field = "digit4_margin_vs_" + name
            values = [r[field] for r in group if r[field] is not None]
            result["mean_" + field] = statistics.fmean(values) if values else None
        return result

    # Empirical gold-page quartiles keep equal pages together, including ties.
    ordered = sorted(r["gold_page"] for r in rows)
    boundaries = [ordered[math.ceil(len(rows) * i / 4) - 1] for i in (1, 2, 3)]
    groups = [[] for _ in range(4)]
    for r in rows:
        groups[sum(r["gold_page"] > b for b in boundaries)].append(r)
    result = dict(aggregate(rows), seq_len=length, requests=rows, quartile_boundaries=boundaries,
                  quartiles={f"Q{i}": aggregate(group) for i, group in enumerate(groups, 1)})
    if length == 16384:
        result["page_108"] = {"<108": aggregate([r for r in rows if r["gold_page"] < 108]),
                              ">=108": aggregate([r for r in rows if r["gold_page"] >= 108])}
    return result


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
    fresh = row["p_fresh_rerouted"]
    changed = statistics.fmean(p != r for p, r in zip(row["p_nat"], fresh, strict=True))
    row["metrics"].update(route_rerouted_rebind_paired=float(tuple(fresh) == row["gold_pages"]),
                          route_rebind_page_change_rate=changed,
                          M_I_A_second=float(pred == second), M_I_A_first=float(pred == first),
                          p_nat_eq_p_unrel_w0=float(same[0]), p_nat_eq_p_unrel_w1=float(same[1]),
                          p_nat_eq_p_unrel_rate=statistics.fmean(same))
    if row["arm"] == "query_blind" and not all(same):
        raise AssertionError("constant-query control used entity information")
    if row["arm"] == "c0_static" and any(row["metrics"][k + "_genuine_donor_redirect"]
                                         for k in ("route", "frozen_gen", "copy_gen")):
        raise AssertionError("static control produced a donor redirect")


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


def _crossed_scores(pages, gold):
    return stage._crossed_metrics([[p == g for p, g in zip(pred, want, strict=True)]
                                   for pred, want in zip(pages, gold, strict=True)])


def _routed_generation(row, doc, endpoint, decode):
    if row["kind"] == "crossed":
        qs = doc.worlds[0].question_ids
        tokens = [[decode(endpoint, "natural", q, page) for q, page in zip(qs, world, strict=True)]
                  for world in row["p_nat"]]
        return tokens, _crossed_scores(tokens, row["answer_ids"])
    c = doc.control_doc
    target = [decode(endpoint, "natural", c.question_ids, p) for p in row["p_nat"]]
    other = [decode(endpoint, "natural", c.unrelated_question_ids, p) for p in row["p_unrel"]]
    paired = tuple(target) == row["answer_ids"]
    unrelated = [t == c.unrelated_answer_ids for t in other]
    return (dict(gen_nat=target, gen_unrel=other),
            dict(paired=float(paired), unrelated=statistics.fmean(unrelated),
                 joint4=float(paired and all(unrelated))))


def _route_crossed(row, doc, tok, router, override, inputs, item, decode):
    answers = [[bench._encode(tok, a) for a in w.answers] for w in doc.worlds]
    logits, _, _ = _score(router, doc.page_size, inputs, item.excluded_pages, override)
    pages = logits.argmax(-1).tolist()
    metrics = _crossed_scores(pages, item.gold_pages)
    metrics.update(p0_eq_p1_rate=statistics.fmean(a == b for a, b, _ in pages),
                   p0_eq_p1_eq_p2_rate=statistics.fmean(a == b == c for a, b, c in pages))
    if router.arm == "query_blind" and metrics["p0_eq_p1_eq_p2_rate"] != 1.:
        raise AssertionError("constant-query control used entity information")
    row.update(entities=doc.worlds[0].entities, gold_pages=item.gold_pages, answer_ids=answers,
               p_nat=pages, gen_token_ids={}, metrics=metrics)
    for endpoint in ("frozen", "copy"):
        tokens, scores = _routed_generation(row, doc, endpoint, decode)
        row["gen_token_ids"][endpoint] = tokens
        metrics.update({f"{endpoint}_gen_{k}": v for k, v in scores.items()})


def _pair_features(reader, tok, pair, inputs, fresh, new_host):
    writer, archive, questions = inputs
    c, r = _worlds(pair)
    size = reader.page_size
    start = c.directive_page * size
    feat = stage._Features(archive, writer[:1], writer[1:, start:start + size], questions,
                           c.directive_page, (c.gold_page, r.gold_page), c.unrelated_gold_page)
    stop = archive.size(1)
    ids = _archive_ids(tok, fresh, stop).to(archive.device)
    fresh_archive = torch.cat((new_host.writer_hidden[:, :stop], reader.backbone.get_input_embeddings()(ids)), -1)
    return feat, replace(new_host, writer_hidden=fresh_archive)


def _route_pair(row, pair, fresh, tok, router, override, features, decode):
    c, r = _worlds(pair)
    feat, rebound = features
    # Bind the intervention only to this invocation. The original NoPE
    # intervention code calls build_state_with_cuts(..., return_latch=True).
    if override:
        router = SimpleNamespace(
            build_state_with_cuts=partial(router.build_state_with_cuts, decay_override=override),
            encode_archive_addresses=router.encode_archive_addresses, score_pages=router.score_pages)
    row.update(protocol="exchangeable", entities=(c.entity, c.unrelated_entity), gold_pages=feat.gold,
               unrelated_gold_page=feat.unrelated, answers=(c.answer, r.answer),
               answer_ids=(c.answer_ids, r.answer_ids), unrelated_answer=c.unrelated_answer,
               unrelated_answer_ids=c.unrelated_answer_ids, fresh_answers=[w.answer for w in _worlds(fresh)],
               fresh_answer_ids=[w.answer_ids for w in _worlds(fresh)],
               **stage._route_pair(router, feat, pair, rebound, stage.build_manifests(tok)[pair.split]))
    for endpoint in ("frozen", "copy"):
        stage._generate_pair(row, pair, fresh, tok, decode, endpoint, prompt=False)
    _pair_forensics(row)


def _document(args, readers, tok, models, report, requests, candidates, length, crossed, seed, index, fresh_seed):
    """One shared neutral host, plus its payload rebind, for every arm and clamp."""
    reader = readers["frozen"]
    make = stage.make_crossed_quartet if crossed else stage.make_exchangeable_pair
    doc = make(tok, length, args.split, seed, index=index, page_size=reader.page_size,
               local_window=reader.local_window)
    host, item = _prefill(reader, tok, doc)
    inputs = _inputs(reader, item)
    with ExitStack() as audits:
        digest = audits.enter_context(stage._audit(host))
        if not crossed:
            fresh = bench.rebind_archive_payloads(doc, tok, fresh_seed)
            new_host = stage._neutral_host(reader, tok, fresh)
            rebound = audits.enter_context(stage._audit(new_host))
            if digest == rebound:
                raise AssertionError("fresh payloads did not change the decoder cache")
            features = _pair_features(reader, tok, doc, inputs, fresh, new_host)

        @lru_cache(maxsize=None)
        def decode(endpoint, intervention, q, page):
            # Keep swap independent for the exchange test. Only fresh sees
            # rebound KV. Forced gold shares the natural request cache.
            return stage._decode(readers[endpoint], new_host if intervention == "fresh" else host,
                                 q, page, item.excluded_pages)

        rows, gamma = {}, {}
        for key, (router, override) in models.items():
            arm, ck = key
            row = dict(kind="crossed" if crossed else "pair", arm=arm, checkpoint=ck,
                       checkpoint_sha256=report["arms"][arm][ck]["sha256"], split=args.split,
                       seed=seed, index=index, seq_len=length, prefix_sha256=digest,
                       excluded_pages=item.excluded_pages)
            if crossed:
                _route_crossed(row, doc, tok, router, override, inputs, item, decode)
            else:
                row.update(fresh_prefix_sha256=rebound, rebind_seed=fresh_seed)
                _route_pair(row, doc, fresh, tok, router, override, features, decode)
            row["metrics"]["mean_alpha"] = router.last_mean_alpha.item()
            if router.last_decay_tensor is not None:
                gamma[key] = router.last_decay_tensor.cpu()
                row["decay_intervals"] = _decay_intervals(doc, gamma[key])
            if router.last_a3_stats is not None:
                # The final nonzero read is the unrelated question in both designs.
                row["a3_unrelated"] = {k: v.mean().item() for k, v in router.last_a3_stats.items()}
            if key == ("a4_wy", "final") and "length_calibrated_copy" in readers:
                tokens, scores = _routed_generation(row, doc, "length_calibrated_copy", decode)
                row["length_calibrated_copy_gen"] = dict(gen_token_ids=tokens, metrics=scores)
            rows[key] = row
        for endpoint, unique in requests.items():
            _inspect_reader(unique, readers[endpoint], endpoint, doc, tok, host, digest,
                            item.excluded_pages, decode, candidates)
    return rows, gamma


def _panel_summary(rows, gamma):
    first = rows[0]
    ck, digest = first["checkpoint"], first["checkpoint_sha256"]
    if first["kind"] == "pair":
        panel = stage._summarize(rows)
        original = [row["metrics"]["route_paired"] for row in rows]
        panel["route_retain_denominator"] = int(sum(original))
        panel["route_rerouted_rebind_retain"] = stage._retention(
            original, [row["metrics"]["route_rerouted_rebind_paired"] for row in rows])
        target = sum(p == g for row in rows for p, g in zip(row["p_nat"], row["gold_pages"], strict=True))
        other = sum(p == row["unrelated_gold_page"] for row in rows for p in row["p_unrel"])
        panel["balanced_routing"] = dict(target_hits=target, unrelated_hits=other,
                                         total_hits=target + other, denominator=4 * len(rows),
                                         accuracy=(target + other) / (4 * len(rows)),
                                         checkpoint=ck, checkpoint_sha256=digest)
        if first["arm"] == "query_blind" and panel["balanced_routing"]["accuracy"] > .5:
            raise AssertionError("query-blind balanced routing exceeded 50%")
    else:
        panel = dict(_crossed_summary(rows), n_quartets=len(rows), seq_len=first["seq_len"],
                     prefix_kv_immutable=True)
    panel.update(checkpoint=ck, checkpoint_sha256=digest, diagnostic_only=ck == "best")
    if gamma:
        panel["gdn_decay_telemetry"] = _decay_summary(rows, gamma)
    if "a3_unrelated" in first:
        panel["a3_unrelated"] = stage._means([r["a3_unrelated"] for r in rows])
    return panel


@torch.no_grad()
def _eval_panels(args, readers, tok, models, report, examples):
    seeds = report["namespace_seeds"]
    endpoints = ["copy"] if args.reader_diagnostics else []
    if args.calibrate_length_reader:
        endpoints.append("length_calibrated_copy")
        report["length_calibrated_copy_gen"] = dict(diagnostic_only=True, reader_diagnostics={},
                                                   reader_sha256=report["length_calibrated_copy_reader_sha256"])
    candidates = _digit_candidates(tok) if endpoints else {}
    if args.reader_diagnostics:
        report["reader_diagnostics"] = {}
    for label, length, pairs, quartets in (("4k", args.seq_len, args.eval_pairs, args.crossed_pairs),
                                           ("16k", 16384, args.eval_16k_pairs, args.crossed_16k_pairs)):
        if not (pairs or quartets):
            continue
        requests = {endpoint: {} for endpoint in endpoints}
        rebind = random.Random(seeds[f"rebind/{length}"])
        for crossed, count in ((False, pairs), (True, quartets)):
            if count == 0:
                continue
            name = ("crossed_" if crossed else "eval_") + label
            seed = random.Random(seeds[name]).getrandbits(63)
            panels, gamma = ({key: [] for key in models} for _ in range(2))
            print(f"Evaluating {args.split} {name}, n={count}", flush=True)
            for index in range(count):
                rows, decays = _document(args, readers, tok, models, report, requests, candidates,
                                         length, crossed, seed, index, rebind.getrandbits(63))
                for key, row in rows.items():
                    panels[key].append(row)
                    examples.append(row)
                    if key in decays:
                        gamma[key].append(decays[key])
                if (index + 1) % 16 == 0:
                    print(f"{name} {index + 1}/{count}", flush=True)
            hashes = sorted(row["prefix_sha256"] for row in next(iter(panels.values())))
            if len(set(hashes)) != count:
                raise AssertionError("duplicate reporting document")
            report["doc_hashes"][name] = hashes
            for key, rows in panels.items():
                arm, ck = key
                panel = _panel_summary(rows, gamma[key])
                report["arms"][arm][("best_" if ck == "best" else "") + name] = panel
                if "length_calibrated_copy_gen" in rows[0]:
                    report["length_calibrated_copy_gen"][name] = dict(
                        stage._means([r["length_calibrated_copy_gen"]["metrics"] for r in rows]),
                        checkpoint=ck, checkpoint_sha256=panel["checkpoint_sha256"])
        for endpoint, unique in requests.items():
            dest = report if endpoint == "copy" else report["length_calibrated_copy_gen"]
            dest["reader_diagnostics"][label] = _reader_summary(unique, length)


def _check_confirmation(args, report, cache_key, frozen):
    """Bind the verified, on-disk training manifest to the five-seed freeze."""
    from remapkv.regime2 import kvbind_eval_gates as gates

    if (args.preset != "stageD_eval" or args.mode != "eval" or not args.unlock_sealed_test
            or args.confirmation_manifest is None or args.arms != PRIMARY_ARMS
            or args.eval_checkpoints != "final"):
        raise RuntimeError("sealed test requires authorized stageD_eval")
    try:
        confirmation, digest = gates._load_confirmation(args.confirmation_manifest)
        if (confirmation["implementation_sha256"] != _implementation_sha256()
                or confirmation["frozen_files_sha256"] != frozen
                or confirmation["model_weight_sha256"] != cache_key["model_weight_sha256"]):
            raise RuntimeError("confirmation manifest does not match the live code, files or model")
        gates._match_confirmation(confirmation, args.seed, report)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, AssertionError) as exc:
        raise RuntimeError(f"invalid Stage D confirmation manifest: {exc}") from exc
    return digest


def _evaluate(args, reader, tok, options, cache_key, frozen, seeds, examples):
    directory = args.ckpt_dir
    manifest = directory / "train_manifest.json"
    if not manifest.is_file():
        raise RuntimeError(f"missing training manifest {manifest}")
    data = manifest.read_bytes()
    report = json.loads(data)
    _check_manifest(args, report, cache_key, frozen)
    if not set(args.arms).issubset(report["arms"]):
        raise RuntimeError("training incomplete for requested arms")
    report.update(train_manifest_sha256=_sha(data), namespace_seeds=seeds, doc_hashes={})
    if args.split == "test":
        report["confirmation_manifest_sha256"] = _check_confirmation(args, report, cache_key, frozen)
    report["arms"] = {arm: report["arms"][arm] for arm in args.arms}
    loaded = []

    def load(module, entry):
        module.load_state_dict(_read_weights(directory, entry), strict=True)
        module.eval().requires_grad_(False)
        if stage._weights_sha(module) != entry["sha256"]:
            raise RuntimeError(f"loaded weights differ from checkpoint {entry['file']}")
        loaded.append((module, entry))

    master = _new_router(args, reader, "a4_wy")
    load(master, report["artifacts"]["shared_init"])
    readers = {"frozen": reader}
    for name in ("copy", "length_calibrated_copy"):
        if name != "copy" and not args.calibrate_length_reader:
            continue
        artifact = name + "_reader"
        if artifact not in report["artifacts"]:
            raise RuntimeError(f"missing {artifact}, eval cannot calibrate readers")
        adapter = _new_copy(reader, options).eval()
        load(adapter.adapters, report["artifacts"][artifact])
        readers[name] = adapter
    models = {}
    for arm in args.arms:
        for ck in args.eval_checkpoints.split(","):
            router = _new_router(args, reader, arm).to(reader.backbone.device)
            load(router, report["arms"][arm][ck])
            for name in ("W_ent", "W_addr"):
                if not torch.equal(getattr(router, name).weight.cpu(), getattr(master, name).weight):
                    raise RuntimeError(f"{arm} {ck} does not match the frozen projections")
            models[arm, ck] = router, None
    if args.gdn_decay_clamps and "a2_gdn" in args.arms:
        original = report["arms"]["a2_gdn"]
        for key, override in (("a2_gdn_clamp_one", "one"), ("a2_gdn_clamp_init", "init_bias")):
            models[key, "final"] = models["a2_gdn", "final"][0], override
            report["arms"][key] = dict(final=original["final"], diagnostic_only=True,
                                       decay_override=override, gradients_finite=original["gradients_finite"])
    report["copy_reader_sha256_before_eval"] = stage._weights_sha(readers["copy"].adapters)
    _eval_panels(args, readers, tok, models, report, examples)
    for module, entry in loaded:
        if stage._weights_sha(module) != entry["sha256"]:
            raise RuntimeError(f"weights changed during evaluation: {entry['file']}")
        _read_weights(directory, entry)
    if manifest.read_bytes() != data:
        raise RuntimeError("train_manifest.json changed during evaluation")
    if args.split == "test" and _sha(args.confirmation_manifest.read_bytes()) != report["confirmation_manifest_sha256"]:
        raise RuntimeError("confirmation manifest changed during evaluation")
    report["copy_reader_sha256_after_eval"] = stage._weights_sha(readers["copy"].adapters)
    report["prefix_kv_immutable"] = True
    return report


def _namespace_seeds(args):
    namespaces = ("cache", "validation", "train_order", "copy_reader", "length_calibrated_copy_reader",
                  "eval_4k", "eval_16k", "crossed_4k", "crossed_16k", "backbone", "master_init",
                  f"rebind/{args.seq_len}", "rebind/16384", *("init/" + a for a in args.arms))
    return {ns: phase_namespace_seed(args.phase, args.seed, ns) for ns in namespaces}


def _run(args, examples):
    frozen = verify_frozen_files()
    seeds = _namespace_seeds(args)
    torch.manual_seed(seeds["backbone"])
    tiny = args.model_path == "tiny"
    model, tok, opts = _load(args.model_path, args.device, torch.float32 if tiny else torch.bfloat16)
    if tiny:
        tok = stage.TinyTokenizer()
        model.resize_token_embeddings(tok.vocab_size, mean_resizing=False)
        model.requires_grad_(False).eval()
    architecture = {k: getattr(model.config, k, None) for k in PRODUCTION_ARCHITECTURE}
    architecture["head_dim"] = architecture["head_dim"] or model.config.hidden_size // model.config.num_attention_heads
    production = not tiny and architecture == PRODUCTION_ARCHITECTURE
    if args.preset not in ("custom", "smoke") and not production:
        raise RuntimeError("locked Stage C/D presets require Qwen2.5-1.5B-Instruct")
    opts["top_k"] = 1
    reader = RopeAdapter(model, "oracle_evidence", **opts).eval()
    key = _cache_key(args, tok)
    if args.preset not in ("custom", "smoke") and key["model_weight_sha256"] == "tiny":
        raise RuntimeError("locked Stage C/D presets require a local model weight directory")
    if args.mode != "eval":
        report = _train_all(args, reader, tok, opts, seeds, key, frozen)
    if args.mode != "train":
        # Even combined runs must cross the same verified, on-disk boundary.
        report = _evaluate(args, reader, tok, opts, key, frozen, seeds, examples)
    else:
        report.update(doc_hashes={}, prefix_kv_immutable=None)
    if any(p.requires_grad for p in model.parameters()) or model.training:
        raise AssertionError("backbone must stay frozen")
    if report["implementation_sha256"] != _implementation_sha256():
        raise RuntimeError("production code changed during the run")
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "out_json"}
    report.update(settings=settings, architecture=f"CausalKVBind-W{args.window}", model_architecture=architecture,
                  production_model=production, backbone_frozen=True, reader_settings=opts,
                  namespace_seeds=seeds, torch_version=torch.__version__, writer_masks=dict(h12=bench._MASK, h0="XXXX"),
                  crossed_isolation_granularity="page_granular_outside_excluded_directive_pages",
                  frozen_files_sha256=verify_frozen_files())
    return report


def main(argv=None):
    args = _arguments(argv)
    start = time.perf_counter()
    examples = []
    threads = torch.get_num_threads()
    try:
        if args.device == "cpu" and args.model_path == "tiny":
            torch.set_num_threads(1)
        report = _run(args, examples)
    finally:
        torch.set_num_threads(threads)
    path = args.out_json
    sibling = path.with_name(path.stem + "_examples.jsonl.gz")
    raw = b"".join((json.dumps(row, allow_nan=False) + "\n").encode() for row in examples)
    compressed = gzip.compress(raw, mtime=0)
    with _atomic(sibling) as tmp:
        tmp.write_bytes(compressed)
    report.update(examples=sibling.name, examples_sha256=_sha(raw), examples_gz_sha256=_sha(compressed),
                  example_count=len(examples), wall_sec=time.perf_counter() - start)
    _json(path, report)
    print(f"{args.mode} complete: {len(examples)} predictions, {report['wall_sec']:.1f}s, {path}", flush=True)
    return report


if __name__ == "__main__":
    main()
