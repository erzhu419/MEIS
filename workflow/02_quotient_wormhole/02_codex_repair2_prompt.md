# Codex Cycle-2 Surgical Repair: Fix Remaining P0-1 (`equivalence.py:139`)

Please respond strictly in **English**.

## Scope & Frozen Boundaries
Work ONLY inside `/home/erzhu419/mine_code/MEIS/.meis_v3_quotient_wt` on:
1. `hegelkv/quotient/equivalence.py`
2. `hegelkv/tests/test_quotient_wormhole.py`

DO NOT touch `remapkv/`, `hegelkv/interface.py`, `hegelkv/__init__.py`, `hegelkv/modules/`, `hegelkv/executor.py`, `hegelkv/train_eval.py`, or `hegelkv/r6_qwen_adapter.py`.

## Exact Issue to Fix (from Tier-L Re-Verify Cycle 1)
In `hegelkv/quotient/equivalence.py:139`:
```python
delta = key - key.sum(1, keepdim=True) / count.clamp_min(1)[..., None]
```
Appending masked zero suffix pages (e.g., 25 vs 29 allocated leaves with identical 24 visible leaves) changes FP32 reduction tree grouping by `2.98e-8`, flipping discrete peer selection in near-tie cases (parent 1 peer changed from `0` to `None`, 4 valid glued offers disappeared, and sham mode changed too).

### Minimal Surgical Fix
Compute each row's level mean **strictly over its own visible elements in ascending node order** so that neither masked suffix padding nor other rows in the batch can change a single bit of the mean:
```python
mean = torch.stack([
    key[b, valid[b]].double().mean(0)
    if valid[b].any()
    else key.new_zeros(key.size(-1), dtype=torch.float64)
    for b in range(key.size(0))
]).to(key.dtype)
delta = key - mean[:, None]
```
Wait — check gradient flow and empty-valid case:
- `key[b, valid[b]]` preserves autograd gradients cleanly back into `key` for all valid nodes.
- Casting to `double()` before `.mean(0)` and back to `key.dtype` (`float32`) eliminates rounding drift completely and avoids any `inf/NaN` when a row has 0 valid nodes (`count == 0`).
- Wait — avoid calling `valid[b].any()` host-sync in a Python loop if you want zero extra CUDA syncs: you can check `counts = valid.sum(1).tolist()` once per level (only 3–5 levels per forward!) and slice `key[b, valid[b]]` only when `counts[b] > 0` (keeping `key[b, :0].sum(0)` or `zeros` for `counts[b] == 0` so autograd stays clean). Even better: check if `delta` needs masking with `~valid[..., None]` afterward (yes, line 141 already does `keep = valid & ...` and `delta.masked_fill(~keep[..., None], 0)`).

### Regression Test
Add a regression test in `hegelkv/tests/test_quotient_wormhole.py` reproducing the exact Tier-L Cycle-1 case (`state_dim=16`, `degree=2`, identity directory projection, seed 51, 24 identical visible leaves, **25 vs 29** allocated leaves — plus checking **24 vs 25 vs 29** in both normal and `sham_quotient=True` modes) asserting **bit-identical** level-local `peer_ids`, `peer_valid`, and `peer_weight` across every level!

## Verification
- `python3 -m py_compile hegelkv/quotient/equivalence.py hegelkv/tests/test_quotient_wormhole.py`
- Run the single new regression test on CPU if fast (`pytest -q hegelkv/tests/test_quotient_wormhole.py -k suffix`)
- Confirm `git diff --exit-code 6f627e5 -- remapkv/ hegelkv/interface.py hegelkv/__init__.py hegelkv/modules/ hegelkv/executor.py`
- Return concise summary + diff stat.
