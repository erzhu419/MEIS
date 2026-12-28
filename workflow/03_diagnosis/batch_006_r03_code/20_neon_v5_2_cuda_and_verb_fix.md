# Surgical Fix — Stage 0A v5.2 CUDA Graph Stream Isolation + Equal-Char Test Verb Pair

Please respond strictly in **English**. Keep edits strictly inside the existing 4 whitelisted files (`rope_adapter.py`, `stage0a_benchmark.py`, `test_regime2_stage0.py`; do NOT touch `core.py` or `phase2_benchmark.py`).

## Fix 1 — CUDA Graph Stream-Isolation Bug (`remapkv/regime2/rope_adapter.py`)
Running full CUDA pytest on our local RTX 4060 (PyTorch 2.8) passed `552/553` Stage 0A tests and failed ONLY `test_smooth_inverse_trace_and_gradients_against_cholesky[cuda]` with:
`torch.AcceleratorError: CUDA error: operation would make the legacy stream depend on a capturing blocking stream`
inside `_capture_inverse_chunk()` at `gradients = torch.autograd.grad(outputs, variables, incoming)`.

**Verified Root Cause**:
- When `writer(x, ...)` runs first on Stream 0 (legacy stream, e.g. via `core.cached_solve32`), PyTorch attaches Stream 0 to `self.stats.weight`'s autograd metadata.
- Then `_capture_inverse_chunk` captures `torch.autograd.grad(outputs, (*buffers[:-1], weight), incoming)` directly against the outer `self.stats.weight` on private `stream`, causing PyTorch's autograd engine to synchronize `stream` (capturing) with Stream 0 (legacy).
- Note: `torch.cuda.synchronize()` before capture does NOT fix it; isolating `weight` inside `with torch.cuda.stream(stream):` DOES.

**Required Fix**:
1. Inside `_capture_inverse_chunk`, allocate a stream-local `weight_buf = weight.detach().clone(memory_format=torch.contiguous_format).requires_grad_(grad)` inside `with torch.cuda.stream(stream):`.
2. Thread an optional `stats_weight=None` parameter into `_admit`, `_transition`, and `_inverse_steps` (calling `F.linear(statistics, self.stats.weight if stats_weight is None else stats_weight).squeeze(-1)`).
3. Pass `stats_weight=weight_buf` in both warmup and captured `self._inverse_steps(...)`, set `variables = (*buffers[:-1], weight_buf)`, and copy `weight_buf.copy_(stats_w)` inside `replay(values, stats_w)` (called from `Chunk.forward` and `Chunk.backward` using `inputs[-1]` / `saved_tensors[-1]`).
4. Note: because `weight_buf` is now copied on every replay, the graph cache key no longer even depends on `weight.data_ptr()` (still include `(stream, batch, grad, trace, self.writer_gate, weight.shape, weight.dtype)`).

## Fix 2 — Equal-Character Test Verb Pair (`stage0a_benchmark.py`, `test_regime2_stage0.py`)
1. In `stage0a_benchmark.py`, replace `("enabled", "disabled")` (7 vs 8 chars) with `("retained", "replaced")` (8 vs 8 chars — already live-verified on official `Qwen2.5-1.5B-Instruct` tokenizer as `tok=(1,1)` and exact `17/17` full directive tokens across both orders!).
2. Update `test_regime2_stage0.py` to expect `("retained", "replaced")` AND add an explicit test verifying `len(pos) == len(neg)` for every verb pair across `train`/`dev`/`test` and that the shorter-clause character heuristic scores exact 50% (chance) across all 3 splits!

## Verification
Run `pytest -q remapkv/tests/test_regime2_stage0.py`, `git diff --check`, and verify `core.py` & `phase2_benchmark.py` SHA-256 hashes are unchanged.
