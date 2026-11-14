#!/usr/bin/env bash
# Once per user ON the VM, from inside the cloned repo.
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync --all-extras
[[ -f .env ]] || cp .env.example .env
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA not visible'; print('torch CUDA OK')"
set -a; source .env; set +a
gcloud storage ls "${POSBIAS_GCS_BUCKET}" >/dev/null 2>&1 && echo "bucket OK" \
  || echo "no bucket access yet: send your VM service account to Kane"
make demo
