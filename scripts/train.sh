#!/usr/bin/env bash
# Launch one training process per GPU on this machine.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec torchrun --standalone --nproc-per-node="${GPU_NUM:-1}" main_finetune.py --eval false "$@"
