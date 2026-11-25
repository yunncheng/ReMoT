#!/usr/bin/env bash
# Evaluate a single benchmark with the published frozen readout policy.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec torchrun --standalone --nproc-per-node="${GPU_NUM:-1}" main_finetune.py --eval true "$@"
