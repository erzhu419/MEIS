#!/usr/bin/env bash
set -euo pipefail
export PATH="/home/erzhu419/.local/bin:/home/erzhu419/.nvm/versions/node/v22.17.1/bin:$PATH"
cd /home/erzhu419/mine_code/MEIS/.meis_v5_wt
echo "Week-1b Codex build starting on $(which codex) in $(pwd)"
codex exec --sandbox workspace-write -m gpt-6.3-astra -c 'model_reasoning_effort="ultra"' \
  -o workflow/04_meis_v5_arch/w1b_pilot/reports/codex_w1b_build.md \
  - < workflow/04_meis_v5_arch/w1b_pilot/prompts/codex_w1b_build.md
