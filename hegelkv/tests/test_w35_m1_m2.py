"""Directory routing and CUDA capture regressions for M1, M2 and M3."""
from contextlib import contextmanager
from threading import local
from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional as F

from hegelkv.modules import m1_hegel, m2_hegel, m3_vanilla
from hegelkv.testing import make_tiny_config


@torch.no_grad()
def test_directory_averages_raw_child_descriptors_and_preserves_page_counts():
    cfg = make_tiny_config(state_dim=4)
    tree = m2_hegel.build(cfg, edges_off=True)
    tree.split_bias.fill_(2)  # Identical pairs always merge.
    filler, evidence, tail, _ = torch.eye(cfg.state_dim)
    pages = filler.repeat(1, 99, 1)
    pages[0, 96] = 4 * evidence
    pages[0, 98] = tail
    complete = torch.ones(1, 99, dtype=torch.bool)
    complete[0, 97] = False  # Separate the evidence and the final singleton.
    bank, _, _ = tree.index(pages, complete)

    directory, last, pad1, pad2 = bank.children[0, -1].tolist()
    assert last >= 0 and pad1 == pad2 == -1
    children = bank.children[0, directory]
    spans = bank.span[0, children] // cfg.page
    assert (spans[:, 1] - spans[:, 0]).tolist() == [32, 32, 32, 1]
    assert bank.postable[0, directory] and not bank.postable[0, -1]
    torch.testing.assert_close(bank.summary[0, directory], pages[0, :97].mean(0))
    torch.testing.assert_close(bank.summary[0, -1], pages[complete].mean(0))

    route = (3 * filler + 4 * evidence) / 4
    key = bank.key[0, directory]
    torch.testing.assert_close(key, F.normalize(route, dim=0))
    assert not torch.allclose(key, F.normalize(bank.summary[0, directory], dim=0))
    assert not torch.allclose(key, F.normalize(bank.key[0, children].mean(0), dim=0))
    torch.testing.assert_close(bank.key[0, -1], F.normalize((route + tail) / 2, dim=0))
    for node in (directory, -1):
        kids = bank.children[0, node]
        kids = kids[kids >= 0]
        for col, field in enumerate((bank.key, bank.summary)):
            distance = (field[0, kids] - field[0, node]).norm(dim=-1)
            expected = (bank.radius[0, kids, col] + distance).max()
            torch.testing.assert_close(bank.radius[0, node, col], expected)


def _step(x: torch.Tensor) -> torch.Tensor:
    return x.square() + 1


@pytest.mark.parametrize("scripted", [True, False], ids=["torchscript", "environment"])
def test_cuda_eval_bypasses_cuda_before_stream_lookup(monkeypatch, scripted):
    monkeypatch.setenv("HEGELKV_DISABLE_CUDA_GRAPHS", "0" if scripted else "1")
    fn = torch.jit.script(_step) if scripted else _step
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: pytest.fail("unexpected CUDA lookup"))
    x = torch.tensor([-2.0, 0.5, 3.0])
    assert torch.equal(m1_hegel._cuda_eval(fn, x), _step(x))


@pytest.mark.parametrize("failure,raised", [
    ("begin", "begin"), ("body", None), ("end", "end"), ("body+end", "body"),
    ("oom", "oom"),
])
def test_failed_capture_disables_retries_and_only_falls_back_after_clean_end(
    monkeypatch, failure, raised,
):
    monkeypatch.delenv("HEGELKV_DISABLE_CUDA_GRAPHS", raising=False)
    monkeypatch.setattr(m1_hegel, "_replays", local())
    stream = Mock(device=torch.device("cpu"), cuda_stream=0)
    side, graph = Mock(), Mock()
    current = stream

    @contextmanager
    def use_stream(selected):
        nonlocal current
        current = selected
        try:
            yield
        finally:
            current = stream

    def check(stage):
        assert current is side
        if stage in failure:
            raise RuntimeError(stage)

    def step(x):
        if current is side and graph.capture_begin.called:
            if failure == "oom":
                raise torch.OutOfMemoryError("oom")
            check("body")
        return _step(x)

    graph.capture_begin.side_effect = lambda **kwargs: check("begin")
    graph.capture_end.side_effect = lambda: check("end")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: side)
    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)

    x = torch.tensor([3.0])
    if raised:
        with pytest.raises(RuntimeError, match=raised):
            m1_hegel._cuda_eval(step, x)
    else:
        assert torch.equal(m1_hegel._cuda_eval(step, x), _step(x))
        stream.wait_stream.assert_called_once_with(side)
    assert torch.equal(m1_hegel._cuda_eval(step, x + 1), _step(x + 1))
    graph.capture_begin.assert_called_once()
    assert graph.capture_end.call_count == int(failure != "begin")
    graph.replay.assert_not_called()
    assert not m1_hegel._replays.__dict__.get(step)


@torch.no_grad()
def test_m3_vanilla_eval_trigger(monkeypatch):
    monkeypatch.delenv("HEGELKV_DISABLE_CUDA_GRAPHS", raising=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = make_tiny_config()
    model = m3_vanilla.build(cfg).to(device).eval()
    key, value, ctx = torch.randn(3, 2, cfg.state_dim, device=device)
    state = model.init_state(2, device, value.dtype)
    if device.type == "cpu":
        # Select M3's replay branch while keeping all tensor operations on CPU.
        class CudaKey(torch.Tensor):
            is_cuda = True

        key = key.as_subclass(CudaKey)
    evaluate = Mock(wraps=m1_hegel._cuda_eval)
    monkeypatch.setattr(m1_hegel, "_cuda_eval", evaluate)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: pytest.fail("unexpected M3 capture"))
    for count in (1, 2):
        gate, logits, state, aux = model.trigger(key, value, ctx, state, key[:, None])
        assert gate.shape == (2, cfg.shells)
        assert all(torch.isfinite(x).all() for x in (gate, logits, aux))
        assert (state["trigger.seen_count"] == count).all()
        assert torch.equal(state["trigger.last_pred"], value)
    targets = [call.args[0] for call in evaluate.call_args_list]
    assert targets == [m3_vanilla._features, m3_vanilla._admit] * 2
