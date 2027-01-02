#!/usr/bin/env bash
# DINOv2 linear probe on the GPU in WSL (same environment as run_gpu_wsl.sh)
set -e; cd "$(dirname "$0")"
source "$HOME/aam-cnn-gpu/env.sh"; source "$HOME/aam-cnn-gpu/.venv/bin/activate"
cd code
export MPLBACKEND=Agg TF_FORCE_GPU_ALLOW_GROWTH=true
python dinov2_probe.py ../cohn-kanade-organised -O ../results/dinov2_probe "$@"
