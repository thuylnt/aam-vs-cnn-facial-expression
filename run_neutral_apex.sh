#!/usr/bin/env bash
# Neutral->apex experiment (cnn_neutral_apex.py). CPU (Windows uv env) by default; the ConvNeXt
# variants need the GPU: run them in WSL the same way as run_gpu_wsl.sh.
set -e; cd "$(dirname "$0")"; source env.sh; cd code
export MPLBACKEND=Agg
MODELS=${@:-lm_svm apex_cnn pair_cnn pair_hybrid}
for m in $MODELS; do
  echo "[start] $m $(date +%T)"
  uv run python cnn_neutral_apex.py ../cohn-kanade-organised -O ../results/na_$m --model $m --cv 5 -E 250 > ../results/na_$m.log 2>&1
  echo "[done]  $m $(date +%T)  $(grep -a 'balanced accuracy' ../results/na_$m.log | tail -1)"
done
