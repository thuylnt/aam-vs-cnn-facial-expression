#!/usr/bin/env bash
# Re-runs every experiment of the report (CPU, ~1.5 h). Usage: bash run_all.sh
set -e
cd "$(dirname "$0")"; source env.sh; cd code
export MPLBACKEND=Agg TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=${THREADS:-7}
D=../cohn-kanade-organised; R=../results
job() { local name=$1; shift; echo "[start] $name"; uv run python "$@" > $R/$name.log 2>&1; echo "[done]  $name"; }

if [ "${SKIP_AAM:-0}" != 1 ]; then
  job ex3_aam_train aam_pca_train.py $D -O $R/cohn-kanade-organised-aam.model
  job ex3_orange_tab run_save_figs.py $R/figures ex3_orange aam_orange_data_builder.py $R/cohn-kanade-organised-aam.model cohn-kanade-organised-aam.tab --input_dir $D
fi
job ex3_aam_svm aam_orange_evaluate.py cohn-kanade-organised-aam.tab -o $R/ex3_aam_svm_results.txt

# Exercise 4 (emotion) and 5 (gender), 4 jobs at a time
job ex4_sample run_save_figs.py $R/ex4_sample/figures sample cnn_emotion.py $D -O $R/ex4_sample --model sample -E 30 &
job ex4_cnn       cnn_emotion.py $D -O $R/ex4_cnn       --model cnn      -E 250 &
job ex4_transfer  cnn_emotion.py $D -O $R/ex4_transfer  --model transfer -E 100 &
job ex5_cnn       cnn_gender.py  $D -O $R/ex5_cnn       --model cnn      -E 250 &
wait
job ex4_cnn_cv      cnn_emotion.py $D -O $R/ex4_cnn_cv      --model cnn      -E 250 --cv 5 &
job ex4_transfer_cv cnn_emotion.py $D -O $R/ex4_transfer_cv --model transfer -E 100 --cv 5 &
job ex5_transfer    cnn_gender.py  $D -O $R/ex5_transfer    --model transfer -E 100 &
job ex5_random_split cnn_gender.py $D -O $R/ex5_random_split --model transfer -E 100 --split random &
wait
job ex5_cnn_cv      cnn_gender.py  $D -O $R/ex5_cnn_cv      --model cnn      -E 250 --cv 5 &
job ex5_transfer_cv cnn_gender.py  $D -O $R/ex5_transfer_cv --model transfer -E 100 --cv 5 &
wait

job summary_chart make_summary_chart.py $R/figures
echo ALL DONE
