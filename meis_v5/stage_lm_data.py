"""Stream Regime S corpora and stage byte-level BPE data as little-endian uint16."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .config import DOC_SEP_ID, EOS_ID, SPECIAL_TOKEN_IDS, SPECIAL_TOKENS

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

SOURCES = {
    "fineweb": {"repo": "HuggingFaceFW/fineweb-edu", "name": "sample-10BT", "split": "train"},
    "wikitext": {"repo": "Salesforce/wikitext", "name": "wikitext-103-raw-v1", "split": "validation"},
}
VAL_STRIDE = 18
MIRROR = "https://hf-mirror.com"
DEFAULT_ENDPOINT = "https://huggingface.co"
SMALL_SHARD_BYTES = 5 * 1024 * 1024
DEFAULT_FOOTER_CACHE_BYTES = 2 * 1024 * 1024
DEFAULT_READ_CHUNK_BYTES = 4 * 1024 * 1024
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
    for idx, (split, key, text) in enumerate(chain(prefix, stream), start=1):
        if counts[split] < budgets[split]:
            append(split, text, DOC_SEP_ID)
            used[split].add(key)
        if idx % 5000 == 0 or (counts["train"] == train_tokens and counts["val"] == val_tokens):
            print(
                f"[stage_lm_data] fineweb docs={idx} train_tok={counts['train']}/{train_tokens} "
                f"val_tok={counts['val']}/{val_tokens}",
                flush=True,
            )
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


def _parse_total_size(headers: Mapping[str, str]) -> int | None:
    content_range = headers.get("Content-Range") or headers.get("content-range")
    if content_range and "/" in content_range:
        total = content_range.rsplit("/", 1)[-1].strip()
        if total.isdigit():
            return int(total)
    for key in ("x-linked-size", "X-Linked-Size", "Content-Length", "content-length"):
        val = headers.get(key)
        if val and str(val).isdigit():
            return int(val)
    return None


class _HttpRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader for remote Parquet files (reads only footer + early row groups)."""

    def __init__(
        self,
        resolve_url: str,
        *,
        session=None,
        timeout: tuple[float, float] = (10.0, 30.0),
        max_retries: int = 5,
        read_chunk_bytes: int = DEFAULT_READ_CHUNK_BYTES,
        footer_cache_bytes: int = DEFAULT_FOOTER_CACHE_BYTES,
        label: str = "",
    ) -> None:
        super().__init__()
        if session is None:
            import requests

            session = requests.Session()
        self.resolve_url = resolve_url
        self._session = session
        self._timeout = timeout
        self._max_retries = max_retries
        self._read_chunk_bytes = max(1, read_chunk_bytes)
        self._footer_cache_bytes = footer_cache_bytes
        self._label = label or resolve_url
        self._pos = 0
        self.bytes_fetched = 0
        self.range_requests = 0
        self._cache_start = 0
        self._cache = b""
        self._footer_start: int | None = None
        self._footer = b""
        self.supports_range = False
        self.signed_url, self.size = self._probe()
        if self.supports_range and self._footer_cache_bytes > 0 and self.size > 0:
            fstart = max(0, self.size - self._footer_cache_bytes)
            self._footer = self._fetch_range(fstart, self.size - 1)
            self._footer_start = fstart

    def _probe(self) -> tuple[str, int]:
        last_exc: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                resp = self._session.get(
                    self.resolve_url,
                    headers={"Range": "bytes=0-0"},
                    allow_redirects=True,
                    stream=True,
                    timeout=self._timeout,
                )
                try:
                    if resp.status_code == 206:
                        self.supports_range = True
                    elif resp.status_code == 200:
                        self.supports_range = False
                    else:
                        resp.raise_for_status()
                    size = _parse_total_size(resp.headers)
                    if size is None or size < 0:
                        raise _FetchError(f"Missing total content length for {self.resolve_url}")
                    signed_url = resp.url or self.resolve_url
                    return signed_url, size
                finally:
                    resp.close()
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self._max_retries:
                    time.sleep(min(2.0 ** attempt, 8.0))
        raise _FetchError(f"Failed to probe {self.resolve_url}: {last_exc}") from last_exc

    def _fetch_range(self, start: int, end: int) -> bytes:
        last_exc: Exception | None = None
        expected = end - start + 1
        for attempt in range(self._max_retries):
            try:
                resp = self._session.get(
                    self.signed_url,
                    headers={"Range": f"bytes={start}-{end}"},
                    allow_redirects=True,
                    timeout=self._timeout,
                )
                try:
                    if resp.status_code in (401, 403):
                        # Re-resolve expired signed CDN URL once per retry.
                        self.signed_url, _ = self._probe()
                        continue
                    if resp.status_code != 206:
                        raise _FetchError(
                            f"Expected HTTP 206 for Range {start}-{end}, got {resp.status_code}"
                        )
                    data = resp.content
                    if len(data) != expected:
                        raise _FetchError(
                            f"Short HTTP Range read for {start}-{end}: got {len(data)} of {expected} bytes"
                        )
                    self.bytes_fetched += len(data)
                    self.range_requests += 1
                    if self.range_requests == 1 or self.bytes_fetched % (8 * 1024 * 1024) < len(data):
                        print(
                            f"[stage_lm_data] range {self._label}: req={self.range_requests} "
                            f"fetched={self.bytes_fetched / 1e6:.2f}MB/{self.size / 1e6:.1f}MB",
                            flush=True,
                        )
                    return data
                finally:
                    resp.close()
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self._max_retries:
                    time.sleep(min(2.0 ** attempt, 8.0))
        raise _FetchError(f"Range fetch failed {start}-{end} for {self._label}: {last_exc}") from last_exc

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self._pos + offset
        elif whence == io.SEEK_END:
            target = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if target < 0:
            raise ValueError(f"Negative seek position: {target}")
        self._pos = target
        return self._pos

    def _read_slice(self, start: int, end: int) -> bytes:
        # 1. Footer cache hit (parquet metadata & footer reads).
        if self._footer_start is not None and start >= self._footer_start and end <= self.size:
            off = start - self._footer_start
            return self._footer[off : off + (end - start)]
        # 2. Forward read-ahead cache hit.
        cache_end = self._cache_start + len(self._cache)
        if start >= self._cache_start and end <= cache_end:
            off = start - self._cache_start
            return self._cache[off : off + (end - start)]
        # 3. Fetch requested span (with bounded read-ahead when small).
        fetch_end = min(self.size, max(end, start + self._read_chunk_bytes))
        data = self._fetch_range(start, fetch_end - 1)
        self._cache_start = start
        self._cache = data
        return data[: end - start]

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self.size:
            return b""
        if size is None or size < 0:
            end = self.size
        else:
            end = min(self.size, self._pos + size)
        if end <= self._pos:
            return b""
        data = self._read_slice(self._pos, end)
        self._pos += len(data)
        return data

    def readinto(self, buffer) -> int:
        view = memoryview(buffer).cast("B")
        data = self.read(len(view))
        view[: len(data)] = data
        return len(data)


def _curl_download_resumable(url: str, dest: Path, *, max_time: int = 180) -> Path:
    """Download a small or non-Range shard with curl -C - resume & strict timeouts."""
    part = dest.with_suffix(dest.suffix + ".part")
    cmd = [
        "curl", "-fSL", "-C", "-",
        "--connect-timeout", "15",
        "--max-time", str(max_time),
        "--retry", "3",
        "--retry-delay", "2",
        "-o", str(part),
        url,
    ]
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if res.returncode != 0:
        raise _FetchError(f"curl failed ({res.returncode}) for {url}: {res.stderr.strip()[:400]}")
    part.replace(dest)
    return dest


def _parquet_rows(source_file) -> Iterator[dict]:
    """Read bounded batches across row groups, projecting only text and document IDs."""
    from pyarrow.parquet import ParquetFile

    with ParquetFile(source_file) as shard:
        columns = ["text", *(name for name in ("id", "url") if name in shard.schema_arrow.names)]
        n_rg = shard.num_row_groups
        for rg_idx in range(n_rg):
            table = shard.read_row_group(rg_idx, columns=columns)
            fetched = getattr(source_file, "bytes_fetched", None)
            extra = f" bytes_fetched={fetched / 1e6:.2f}MB" if fetched is not None else ""
            print(f"[stage_lm_data] parquet row_group={rg_idx + 1}/{n_rg} rows={table.num_rows}{extra}", flush=True)
            for batch in table.to_batches(max_chunksize=1024):
                yield from batch.to_pylist()


def _stream(source: dict, *, endpoint: str | None = None) -> Iterator[dict]:
    from huggingface_hub import HfApi

    active_endpoint = (endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")
    if source == SOURCES["fineweb"]:
        folder, pattern = "sample/10BT", "*.parquet"
    else:
        folder, pattern = source["name"], f"{source['split']}-*.parquet"
    try:
        api = HfApi(endpoint=active_endpoint)
        entries = api.list_repo_tree(
            repo_id=source["repo"], repo_type="dataset", path_in_repo=folder
        )
        files = sorted(entry.path for entry in entries if Path(entry.path).match(pattern))
        if not files:
            raise FileNotFoundError(f"No shards matching {folder}/{pattern}")
        for filename in files:
            url = f"{active_endpoint}/datasets/{source['repo']}/resolve/main/{filename}"
            reader = _HttpRangeFile(url, label=f"{source['repo']}/{Path(filename).name}")
            if reader.supports_range and reader.size > SMALL_SHARD_BYTES:
                try:
                    yield from _parquet_rows(reader)
                finally:
                    reader.close()
            else:
                reader.close()
                with TemporaryDirectory(prefix="meis-parquet-") as cache:
                    local_path = _curl_download_resumable(url, Path(cache) / Path(filename).name)
                    yield from _parquet_rows(local_path)
    except Exception as exc:
        raise _FetchError(f"Could not stream {source['repo']} ({source['split']}) via {active_endpoint}: {exc}") from exc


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
        print(f"{exc}\nRetrying with HF_ENDPOINT={MIRROR} HF_HUB_DISABLE_XET=1", file=sys.stderr, flush=True)
        # The Hub caches its endpoint at import time.
        argv = [sys.executable, "-m", "meis_v5.stage_lm_data", *sys.argv[1:]]
        os.execve(sys.executable, argv, {**os.environ, "HF_ENDPOINT": MIRROR, "HF_HUB_DISABLE_XET": "1"})
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
