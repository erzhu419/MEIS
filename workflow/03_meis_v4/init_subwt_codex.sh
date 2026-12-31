#!/usr/bin/env bash
set -euo pipefail
MAIN="/home/erzhu419/mine_code/MEIS"
mkdir -p "$MAIN/.meis_v4_wt/workflow/03_meis_v4/reports"
for tag in t1 t2 t3a t3b; do
  wt="$MAIN/.meis_v4_wt_${tag}"
  python3 "$HOME/.aris/relay-dir/loop_controller.py" configure "$wt" \
    --loop-type code \
    --codex-model gpt-6.3-astra \
    --codex-effort ultra \
    --codex-sandbox workspace-write \
    --codex-account-mode auto \
    --no-web \
    --continuous \
    --remind-after-rounds 0 \
    --no-require-evidence
done
echo "All 4 sub-worktrees configured."
