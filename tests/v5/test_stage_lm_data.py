"""Offline HTTP-Range Parquet staging tests with real multi-row-group files."""

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from meis_v5.stage_lm_data import (
    SOURCES,
    _HttpRangeFile,
    _parquet_rows,
    _stream,
    _wiki_articles,
    split_fineweb_documents,
)


class _FakeResponse:
    def __init__(self, url: str, status_code: int, content: bytes, headers: dict[str, str]):
        self.url = url
        self.status_code = status_code
        self.content = content
        self.headers = headers

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def close(self) -> None:
        pass


class _FakeRangeSession:
    def __init__(self, blobs: dict[str, bytes]):
        self.blobs = blobs
        self.requests: list[tuple[str, str]] = []

    def get(self, url: str, *, headers: dict[str, str], allow_redirects: bool = True, stream: bool = False, timeout=None):
        rng = headers.get("Range", "")
        self.requests.append((url, rng))
        blob = self.blobs[url]
        assert rng.startswith("bytes=")
        start_s, end_s = rng[len("bytes="):].split("-", 1)
        start = int(start_s)
        end = min(int(end_s), len(blob) - 1)
        chunk = blob[start : end + 1]
        return _FakeResponse(
            url=url,
            status_code=206,
            content=chunk,
            headers={"Content-Range": f"bytes {start}-{end}/{len(blob)}", "Content-Length": str(len(chunk))},
        )


def test_http_range_reads_first_row_group_without_full_download(tmp_path: Path):
    pq_path = tmp_path / "multi_rg.parquet"
    n_rows = 400
    data = {
        "id": [f"doc_{i}" for i in range(n_rows)],
        "text": [f"row {i} " + ("alpha beta gamma delta " * 80) for i in range(n_rows)],
    }
    pq.write_table(pa.table(data), pq_path, row_group_size=50, compression="snappy")
    blob = pq_path.read_bytes()
    url = "https://example.invalid/multi_rg.parquet"
    session = _FakeRangeSession({url: blob})

    reader = _HttpRangeFile(
        url,
        session=session,
        read_chunk_bytes=8192,
        footer_cache_bytes=4096,
        label="multi_rg",
    )
    try:
        rows = _parquet_rows(reader)
        first = next(rows)
        assert first["id"] == "doc_0"
        assert "alpha beta" in first["text"]
        assert reader.bytes_fetched < len(blob), (
            f"Expected partial read, fetched {reader.bytes_fetched} >= {len(blob)}"
        )
    finally:
        reader.close()


def test_stream_uses_range_for_large_and_curl_for_small(monkeypatch, tmp_path: Path):
    files = {
        "sample/10BT": ["001.parquet", "000.parquet"],
        "wikitext-103-raw-v1": ["train-0.parquet", "validation-0.parquet"],
    }

    class Hub:
        def __init__(self, *, endpoint=None):
            self.endpoint = endpoint

        def list_repo_tree(self, *, repo_id, repo_type, path_in_repo):
            assert repo_type == "dataset"
            return [SimpleNamespace(path=f"{path_in_repo}/{name}") for name in files[path_in_repo]]

    fw_path = tmp_path / "fw.parquet"
    pq.write_table(
        pa.table({"id": ["a", None, None], "url": ["u", "v", "w"], "text": ["one", "two", "three"]}),
        fw_path,
        row_group_size=1,
    )
    wk_path = tmp_path / "wk.parquet"
    pq.write_table(
        pa.table({"text": ["= A =\n", "body\n", "= B =\n"]}),
        wk_path,
        row_group_size=1,
    )

    curl_calls = []

    def fake_curl(url, dest, *, max_time=180):
        curl_calls.append(url)
        dest.write_bytes(wk_path.read_bytes())
        return dest

    class FakeReader(_HttpRangeFile):
        def __init__(self, resolve_url, **kwargs):
            self.supports_range = "fineweb" in resolve_url
            self.size = 10_000_000 if self.supports_range else len(wk_path.read_bytes())
            self._inner = fw_path.open("rb") if self.supports_range else None
            self._pos = 0
            self.bytes_fetched = 0
            self.range_requests = 0

        def read(self, size=-1):
            data = self._inner.read(size)
            self.bytes_fetched += len(data)
            return data

        def seek(self, offset, whence=0):
            self._pos = self._inner.seek(offset, whence)
            return self._pos

        def tell(self):
            return self._pos

        def close(self):
            if self._inner is not None:
                self._inner.close()

    import meis_v5.stage_lm_data as mod

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=Hub))
    monkeypatch.setattr(mod, "_HttpRangeFile", FakeReader)
    monkeypatch.setattr(mod, "_curl_download_resumable", fake_curl)

    with closing(_stream(SOURCES["fineweb"], endpoint="https://hf-mirror.com")) as stream:
        docs = split_fineweb_documents(stream)
        assert next(docs) == ("val", "a", "one")
        assert next(docs) == ("train", "v", "two")
    assert list(_wiki_articles(_stream(SOURCES["wikitext"], endpoint="https://hf-mirror.com"))) == [
        "= A =\nbody\n",
        "= B =\n",
    ]
    assert len(curl_calls) == 1
    assert "validation-0.parquet" in curl_calls[0]
