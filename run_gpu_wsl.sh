#!/usr/bin/env bash
# Subject-independent 5-fold CV of every model on the GPU, inside WSL (Ubuntu). Saves the per-image
# class probabilities (*_cv_proba.npy) used by ensemble.py.
# The GPU environment lives entirely in ~/aam-cnn-gpu (uv, Python, cache, venv); remove it with rm -rf.
# Setup (once): bash setup_gpu_wsl.sh      Run: bash run_gpu_wsl.sh [job ...]
set -e
cd "$(dirname "$0")"
source "$HOME/aam-cnn-gpu/env.sh"; source "$HOME/aam-cnn-gpu/.venv/bin/activate"
cd code
export MPLBACKEND=Agg TF_FORCE_GPU_ALLOW_GROWTH=true
D=../cohn-kanade-organised; R=../results
job() { local name=$1; shift; echo "[start] $name $(date +%T)"; python "$@" > $R/$name.log 2>&1; echo "[done]  $name $(date +%T)"; }

declare -A EPOCHS=([cnn]=250 [hybrid]=250 [transfer]=100 [xception]=100 [convnext]=100 [vit]=60)
# cnn / transfer run through their GPU classes (mixed precision + tf.data, MobileNetV2 at 224x224)
declare -A MODEL=([cnn]=cnn_gpu [hybrid]=hybrid [transfer]=transfer_gpu [xception]=xception [convnext]=convnext [vit]=vit)
declare -A JOBS
for m in cnn hybrid transfer xception convnext vit; do
  JOBS[ex4_${m}_cv]="cnn_emotion.py $D -O $R/ex4_${m}_cv --model ${MODEL[$m]} -E ${EPOCHS[$m]} --cv 5"
  if [ $m != hybrid ]; then JOBS[ex5_${m}_cv]="cnn_gender.py $D -O $R/ex5_${m}_cv --model ${MODEL[$m]} -E ${EPOCHS[$m]} --cv 5"; fi
done
for m in apex_convnext pair_convnext; do   # neutral->apex experiment (cnn_neutral_apex.py)
  JOBS[na_$m]="cnn_neutral_apex.py $D -O $R/na_$m --model $m -E 100 --cv 5"
done
# fastest first, the two ViT runs (~75 min each) last
ORDER=(ex4_cnn_cv ex4_transfer_cv na_apex_convnext na_pair_convnext ex5_cnn_cv ex5_transfer_cv
       ex5_xception_cv ex5_convnext_cv ex4_vit_cv ex5_vit_cv)
[ $# -gt 0 ] && ORDER=("$@")
for n in "${ORDER[@]}"; do job $n ${JOBS[$n]}; done
python ensemble.py $R
echo ALL DONE
