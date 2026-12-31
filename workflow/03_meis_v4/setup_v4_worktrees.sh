#!/usr/bin/env bash
set -euo pipefail

MAIN="/home/erzhu419/mine_code/MEIS"
V4="$MAIN/.meis_v4_wt"

echo "=== 1. Commit V4_BASE ==="
git -C "$V4" add hegelkv/v4/__init__.py workflow/03_meis_v4/00_master_ranked_program.md
if ! git -C "$V4" diff --cached --quiet; then
  git -C "$V4" commit -m "v4: initialize MEIS v4 package and 13-track ranked program"
fi
V4_BASE=$(git -C "$V4" rev-parse HEAD)
echo "V4_BASE=$V4_BASE"

echo "=== 2. Create 4 disjoint Wave 1 sub-worktrees ==="
for spec in \
  "t1:v4/track1-asym-portal" \
  "t2:v4/track2-systems" \
  "t3a:v4/track3a-pde-m1" \
  "t3b:v4/track3b-moe-curv"
do
  tag="${spec%%:*}"
  branch="${spec#*:}"
  wt="$MAIN/.meis_v4_wt_${tag}"
  if [ -d "$wt" ]; then
    echo "Exists: $wt"
  else
    git -C "$MAIN" worktree add -b "$branch" "$wt" "$V4_BASE"
  fi
done

echo "=== 3. Inspect hegelkv/sota_bench & existing test files ==="
ls -la "$V4/hegelkv/sota_bench" "$V4/hegelkv/tests" | head -n 60

echo "=== 4. Probe remote GPU cluster environments (venv, triton, Qwen paths, disk) ==="
for h in jtl110gpu jtl110gpu2 jtl311linux node007; do
  echo "--- HOST: $h ---"
  ssh -n -o ConnectTimeout=8 "$h" '
    ls -d /home/erzhu419/mine_code/MEIS* 2>/dev/null || true
    /home/erzhu419/.venvs/scheduleurm-torch-bench/bin/python -c "import torch, triton; print(\"torch\", torch.__version__, \"triton\", triton.__version__, \"cuda\", torch.version.cuda, \"bf16\", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)" 2>/dev/null || echo "NO_VENV_OR_TRITON"
    find /home/erzhu419/.cache/huggingface/hub /data /mnt /home/erzhu419/models -maxdepth 3 -iname "*qwen2.5*" 2>/dev/null | head -n 10 || true
    df -h /home/erzhu419 | tail -n 1
  ' || echo "SSH_FAIL:$h"
done
echo "=== DONE ==="
