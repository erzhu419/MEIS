"""Stream Regime S corpora and stage byte-level BPE data as little-endian uint16."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .config import DOC_SEP_ID, EOS_ID, SPECIAL_TOKEN_IDS, SPECIAL_TOKENS


SOURCES = {
    "fineweb": {"repo": "HuggingFaceFW/fineweb-edu", "name": "sample-10BT", "split": "train"},
    "wikitext": {"repo": "Salesforce/wikitext", "name": "wikitext-103-raw-v1", "split": "validation"},
}
VAL_STRIDE = 18
MIRROR = "https://hf-mirror.com"
Document = str | Mapping[str, str]


def split_fineweb_documents(rows: Iterable[Document]) -> Iterator[tuple[str, str, str]]:
    """Use the first occurrence of each raw document ID, reserving every 18th row."""
    seen = set()
    for index, row in enumerate(rows):
        text = row if isinstance(row, str) else row["text"]
        key = text if isinstance(row, str) else row.get("id") or row.get("url") or text
        if key in seen or not text.strip():
            continue
        seen.add(key)
        yield ("val" if index % VAL_STRIDE == 0 else "train"), key, text


def train_tokenizer(texts: Iterable[str], vocab_size: int = 16384) -> Tokenizer:
    if not 256 + len(SPECIAL_TOKENS) <= vocab_size <= 65536:
        raise ValueError("vocab_size must fit the full byte alphabet, special tokens and uint16")
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
        special_tokens=list(SPECIAL_TOKENS),
        show_progress=False,
    )
    tokenizer.train_from_iterator(texts, trainer)
    if any(tokenizer.token_to_id(tok) != idx for tok, idx in SPECIAL_TOKEN_IDS.items()):
        raise RuntimeError("BPE training changed the fixed special token IDs")
    # Encode literal strings such as '<doc_sep>' in natural text as ordinary bytes.
    tokenizer.encode_special_tokens = True
    return tokenizer


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verified_manifest(directory: Path, settings: dict) -> dict | None:
    try:
        manifest = json.loads((directory / "dataset_manifest.json").read_text())
        if manifest["overlap"] or any(manifest[k] != v for k, v in settings.items()):
            return None
        for name in (*settings["requested_tokens"], "tokenizer.json"):
            entry = manifest["files"][name]
            path = directory / name
            if name.endswith(".bin") and path.stat().st_size != 2 * entry["tokens"]:
                return None
            if _sha256(path) != entry["sha256"]:
                return None
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return None
    return manifest


def stage_from_documents(
    out_dir: str | Path,
    fineweb: Iterable[Document],
    wikitext: Iterable[Document],
    *,
    train_tokens: int = 34_000_000,
    val_tokens: int = 2_000_000,
    wikitext_tokens: int = 500_000,
    vocab_size: int = 16384,
    skip_existing: bool = False,
    sources: dict | None = None,
) -> dict:
    """Consume both streams once. The finite WikiText validation set is never repeated."""
    directory = Path(out_dir)
    budgets = {"train": train_tokens, "val": val_tokens, "wiki": wikitext_tokens}
    names = {"train": "fineweb_train.bin", "val": "fineweb_val.bin", "wiki": "wikitext103_val.bin"}
    if min(budgets.values()) < 2 or 2 * sum(budgets.values()) >= 120_000_000:
        raise ValueError("Each split needs at least two tokens and all files must fit below 120 MB")
    settings = {
        "requested_tokens": {names[k]: v for k, v in budgets.items()},
        "requested_vocab_size": vocab_size,
        "special_token_ids": SPECIAL_TOKEN_IDS,
        "validation_stride": VAL_STRIDE,
        "sources": sources or {"fineweb": "in-memory", "wikitext": "in-memory"},
    }
    if skip_existing:
        verified = _verified_manifest(directory, settings)
        if verified is not None:
            return verified

    # Replay just the BPE training prefix, then continue the same FineWeb stream.
    stream = split_fineweb_documents(fineweb)
    prefix = []
    characters = 0
    for split, key, text in stream:
        prefix.append((split, key, text))
        if split == "train":
            characters += len(text)
            if characters >= min(train_tokens, 8_000_000):
                break
    if not characters:
        raise RuntimeError("FineWeb returned no training documents")
    tokenizer = train_tokenizer((text for split, _, text in prefix if split == "train"), vocab_size)

    arrays = {k: np.empty(n, dtype="<u2") for k, n in budgets.items()}
    counts = dict.fromkeys(budgets, 0)
    documents = dict.fromkeys(budgets, 0)

    def append(split: str, text: str, separator: int) -> None:
        start = counts[split]
        ids = tokenizer.encode(text).ids
        end = min(start + len(ids), budgets[split] - 1)
        # Keep the last document nonempty if only a separator would fit next.
        if end == budgets[split] - 2 and end - start > 1:
            end -= 1
        arrays[split][start:end] = ids[:end - start]
        arrays[split][end] = separator
        counts[split] = end + 1
        documents[split] += 1

    used = {"train": set(), "val": set()}
    for split, key, text in chain(prefix, stream):
        if counts[split] < budgets[split]:
            append(split, text, DOC_SEP_ID)
            used[split].add(key)
        if counts["train"] == train_tokens and counts["val"] == val_tokens:
            break
    else:
        raise RuntimeError(f"FineWeb ended before reaching the requested budgets, got {counts}")
    overlap = len(used["train"] & used["val"])
    if overlap:
        raise RuntimeError(f"FineWeb split has {overlap} overlapping document IDs")

    for row in wikitext:
        text = row if isinstance(row, str) else row["text"]
        if text.strip():
            append("wiki", text, EOS_ID)
        if counts["wiki"] == wikitext_tokens:
            break
    if not counts["wiki"]:
        raise RuntimeError("WikiText returned no validation documents")

    directory.mkdir(parents=True, exist_ok=True)
    tokenizer_path = directory / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    files = {"tokenizer.json": {"sha256": _sha256(tokenizer_path)}}
    for split, name in names.items():
        path = directory / name
        arrays[split][:counts[split]].tofile(path)
        files[name] = {"tokens": counts[split], "documents": documents[split], "sha256": _sha256(path)}
    manifest = {
        **settings,
        "files": files,
        "overlap": overlap,
        "vocab_size": tokenizer.get_vocab_size(),
        "wikitext_exhausted": counts["wiki"] < wikitext_tokens,
    }
    serialized = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if sum((directory / f).stat().st_size for f in files) + len(serialized.encode()) >= 120_000_000:
        raise ValueError("Staged files exceed the 120 MB size limit")
    (directory / "dataset_manifest.json").write_text(serialized)
    return manifest


class _FetchError(RuntimeError):
    """Network errors can occur both while opening and while iterating a stream."""


def _parquet_rows(path: str | Path) -> Iterator[dict]:
    """Read bounded batches across row groups, projecting only text and document IDs."""
    from pyarrow.parquet import ParquetFile

    with ParquetFile(path) as shard:
        columns = ["text", *(name for name in ("id", "url") if name in shard.schema_arrow.names)]
        for batch in shard.iter_batches(batch_size=1024, columns=columns):
            yield from batch.to_pylist()


def _stream(source: dict) -> Iterator[dict]:
    from huggingface_hub import HfApi, hf_hub_download

    if source == SOURCES["fineweb"]:
        folder, pattern = "sample/10BT", "*.parquet"
    else:
        folder, pattern = source["name"], f"{source['split']}-*.parquet"
    try:
        entries = HfApi().list_repo_tree(
            repo_id=source["repo"], repo_type="dataset", path_in_repo=folder
        )
        files = sorted(entry.path for entry in entries if Path(entry.path).match(pattern))
        if not files:
            raise FileNotFoundError(f"No shards matching {folder}/{pattern}")
        for filename in files:
            # Removing the private cache also removes the Hub's underlying shard blob.
            with TemporaryDirectory(prefix="meis-parquet-") as cache:
                path = hf_hub_download(
                    repo_id=source["repo"], repo_type="dataset", filename=filename, cache_dir=cache
                )
                yield from _parquet_rows(path)
    except Exception as exc:
        raise _FetchError(f"Could not stream {source['repo']} ({source['split']}): {exc}") from exc


def _wiki_articles(rows: Iterable[dict]) -> Iterator[str]:
    """WikiText raw rows are lines. A single pair of equals signs starts an article."""
    lines = []
    for row in rows:
        line = row["text"]
        title = line.strip()
        if lines and title.startswith("= ") and title.endswith(" =") and not title.startswith("= ="):
            yield "".join(lines)
            lines = []
        if lines or title:
            lines.append(line)
    if lines:
        yield "".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--train-tokens", type=int, default=34_000_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--wikitext-tokens", type=int, default=500_000, help="Maximum validation tokens")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    try:
        # A token budget can stop either stream mid-shard. Close both before any retry.
        with closing(_stream(SOURCES["fineweb"])) as fineweb, closing(_stream(SOURCES["wikitext"])) as wiki:
            manifest = stage_from_documents(
                fineweb=fineweb, wikitext=_wiki_articles(wiki), sources=SOURCES, **vars(args)
            )
    except _FetchError as exc:
        if os.environ.get("HF_ENDPOINT") == MIRROR:
            raise
        print(f"{exc}\nRetrying with HF_ENDPOINT={MIRROR}", file=sys.stderr, flush=True)
        # The Hub caches its endpoint at import time.
        argv = [sys.executable, "-m", "meis_v5.stage_lm_data", *sys.argv[1:]]
        os.execve(sys.executable, argv, {**os.environ, "HF_ENDPOINT": MIRROR})
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
