"""Reproducible Regime S microbatches indexed by the global sample step."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from .benchmarks.f1_binding import make_f1_sample
from .benchmarks.f2_interference import CONDITIONS, make_f2_sample
from .benchmarks.f3_atms_revision import make_f3_sample
from .config import DOC_SEP_ID, EOS_ID, ModelConfig, TrainConfig
from .contracts import BatchSample

_TEXT = ("fineweb_train", "fineweb_val", "wikitext103_val")


def _document_starts(tokens: np.ndarray) -> np.ndarray:
    """Index boundaries in bounded slices, retaining only the document starts."""
    starts = [np.array([0])]
    stride = 1 << 20
    for start in range(0, len(tokens) - 1, stride):
        part = tokens[start:min(start + stride, len(tokens) - 1)]
        ends = (part == DOC_SEP_ID) | (part == EOS_ID)
        starts.append(start + 1 + np.flatnonzero(ends))
    return np.concatenate(starts)


class RegimeSDataMixer:
    """Shuffle eight-sample blocks. No hidden random state is needed for resume."""

    def __init__(
        self, data_dir: str | Path | None, cfg: ModelConfig, train_cfg: TrainConfig,
        seed: int, allow_synthetic_text_for_unit_test: bool = False,
    ):
        self.cfg, self.train_cfg, self.seed = cfg, train_cfg, seed
        self._starts = {}
        self._tokens = {}
        if data_dir is not None:
            for split in _TEXT:
                self._tokens[split] = np.memmap(Path(data_dir) / f"{split}.bin", dtype="<u2", mode="r")
        elif allow_synthetic_text_for_unit_test:
            rng = np.random.default_rng(seed)
            for split in _TEXT:
                period = 2 * cfg.chunk_size + 3
                ids = rng.integers(8, cfg.vocab_size, size=64 * period, dtype=np.uint16)
                ids[period - 1::period] = EOS_ID if split == "wikitext103_val" else DOC_SEP_ID
                self._tokens[split] = ids
        else:
            raise FileNotFoundError("Provide data_dir with staged Regime S text files")

        weights = (train_cfg.mix_text, train_cfg.mix_f1, train_cfg.mix_f2, train_cfg.mix_f3)
        self._block = [kind for kind, w in enumerate(weights) for _ in range(round(w * 8))]
        if len(self._block) != 8 or any(self._block.count(i) != 8 * w for i, w in enumerate(weights)):
            raise ValueError("Regime S mix weights must sum to one in eighths")

    def _text(self, split: str, offset: int, seq_len: int) -> BatchSample:
        tokens = self._tokens[split]
        if split not in self._starts:
            self._starts[split] = _document_starts(tokens)
        starts = self._starts[split]
        cycles, pos = np.divmod(np.arange(offset, offset + seq_len + 1), len(tokens))
        doc = np.searchsorted(starts, pos, side="right") - 1
        boundary = (pos[:-1] - starts[doc[:-1]]) % self.cfg.chunk_size
        doc += cycles * len(starts)
        window = tokens[pos].astype(np.int64)
        if window.max() >= self.cfg.vocab_size:
            raise ValueError(f"{split} contains a token outside the model vocabulary")
        targets = window[1:].copy()
        targets[doc[:-1] != doc[1:]] = -100
        return BatchSample(
            kind="text", input_ids=torch.from_numpy(window[None, :-1]),
            target_ids=torch.from_numpy(targets[None, :]),
            doc_ids=torch.from_numpy(doc[None, :-1]), boundary_pos=torch.from_numpy(boundary[None, :]),
            meta={"split": split, "offset": offset},
        )

    def _order(self, block: int) -> list[int]:
        order = self._block.copy()
        random.Random(f"mix:{self.seed}:{block}").shuffle(order)
        return order

    def next_sample(self, seq_len: int, step: int) -> BatchSample:
        """Return sample number step, counting individual sequences from zero."""
        block, lane = divmod(step, 8)
        order = self._order(block)
        kind = order[lane]
        index = block * self._block.count(kind) + order[:lane].count(kind)
        if kind == 0:
            # Keep the token stream contiguous when the curriculum changes T.
            cfg = self.train_cfg
            offset = index * seq_len
            switch = cfg.stage1_end_update * (cfg.global_tokens_per_update // cfg.stage1_seq_len)
            if step >= switch and seq_len == cfg.stage2_seq_len:
                full, rest = divmod(switch, 8)
                prior = full * self._block.count(0) + self._order(full)[:rest].count(0)
                offset += prior * (cfg.stage1_seq_len - seq_len)
            return self._text("fineweb_train", offset, seq_len)

        args = dict(seed=self.seed, family_index=index, seq_len=seq_len, chunk_size=self.cfg.chunk_size)
        if kind == 1:
            return make_f1_sample(**args)
        if kind == 2:
            return make_f2_sample(condition=CONDITIONS[index % len(CONDITIONS)], **args)
        return make_f3_sample(**args)

    def get_val_text_batches(self, split: str, seq_len: int, n_batches: int) -> list[BatchSample]:
        """Validation always begins at the first token, independent of training."""
        if split not in _TEXT[1:]:
            raise ValueError(f"Unknown validation split: {split}")
        return [self._text(split, i * seq_len, seq_len) for i in range(n_batches)]
