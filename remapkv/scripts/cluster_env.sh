#!/usr/bin/env bash
# Keep CUDA_VISIBLE_DEVICES and the rest of the scheduler's environment.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1

conda_gcc=/home/erzhu419/anaconda3/envs/LSTM-RL/bin/x86_64-conda-linux-gnu-gcc
if ! command -v gcc >/dev/null && [[ -x "$conda_gcc" ]]; then
    export CC="$conda_gcc"
fi

for PY in \
    "$HOME/scheduleurm_work/conda_envs/csbapr-gpu-py310/bin/python" \
    "$HOME/.venvs/scheduleurm-torch-bench/bin/python" \
    "$HOME/envs/remapkv/bin/python" \
    "$HOME/miniconda3/envs/csbapr/bin/python" \
    /usr/bin/python3; do
    if [[ -x "$PY" ]] && "$PY" -c '
import sys
if sys.version_info < (3, 10):
    sys.exit(1)
import torch
if not torch.cuda.is_available() or not hasattr(torch.nn, "RMSNorm"):
    sys.exit(1)
import triton, scipy, tqdm
' 2>/dev/null; then
        exec "$PY" "$@"
    fi
done
echo "No Python >= 3.10 with a visible CUDA GPU, PyTorch RMSNorm, Triton, SciPy and tqdm found" >&2
exit 1
