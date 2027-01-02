"""Offline Parquet staging with real row groups and a stub Hub."""

import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq

from meis_v5.stage_lm_data import SOURCES, _stream, _wiki_articles, split_fineweb_documents


def test_parquet_streams_and_early_cleanup(monkeypatch):
    files = {
        "sample/10BT": ["001.parquet", "000.parquet"],
        "wikitext-103-raw-v1": ["train-0.parquet", "validation-0.parquet"],
    }
    downloads = []

    class Hub:
        def list_repo_tree(self, *, repo_id, repo_type, path_in_repo):
            assert repo_type == "dataset"
            return [SimpleNamespace(path=f"{path_in_repo}/{name}") for name in files[path_in_repo]]

    def download(*, repo_id, repo_type, filename, cache_dir):
        assert repo_type == "dataset"
        path = Path(cache_dir) / Path(filename).name
        downloads.append(path)
        if repo_id == SOURCES["fineweb"]["repo"]:
            data = {"id": ["a", None, None], "url": ["u", "v", "w"], "text": ["one", "two", "three"]}
        else:
            data = {"text": ["= A =\n", "body\n", "= B =\n"]}
        pq.write_table(pa.table(data), path, row_group_size=1)
        return str(path)

    hub = SimpleNamespace(HfApi=Hub, hf_hub_download=download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    with closing(_stream(SOURCES["fineweb"])) as stream:
        docs = split_fineweb_documents(stream)
        assert next(docs) == ("val", "a", "one")
        assert next(docs) == ("train", "v", "two")
    assert not downloads[0].exists()
    assert list(_wiki_articles(_stream(SOURCES["wikitext"]))) == ["= A =\nbody\n", "= B =\n"]
    assert [path.name for path in downloads] == ["000.parquet", "validation-0.parquet"]
    assert not downloads[1].exists()
