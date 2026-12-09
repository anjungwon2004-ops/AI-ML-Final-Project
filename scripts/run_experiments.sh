#!/bin/bash
# Experiment chain used in the report (each = LOVO over 18 training videos x 3 seeds + final fit)
cd "$(dirname "$0")"
mkdir -p ../logs
run(){ OMP_NUM_THREADS=1 python p3_experiment.py "$@" > ../logs/$2.log 2>&1; }
run --name E0_baseline   --model mlp --feat raw &
run --name E1_norm       --model mlp --feat norm & wait
run --name E1b_norm_rot  --model mlp --feat norm_rot &
run --name E2_aug        --model mlp --feat norm --aug & wait
run --name E3_motion     --model mlp --feat norm_vel_ang --aug &
run --name E4_cnn        --model cnn --feat norm_vel_ang --aug & wait
run --name E4b_cnn_noaug --model cnn --feat norm_vel_ang &
run --name E6_balance    --model cnn --feat norm_vel_ang --aug --balance & wait
run --name E7_rot15      --model cnn --feat norm_vel_ang --aug --rot 15 &
run --name E5_win60      --model cnn --feat norm_vel_ang --aug --seq 60 & wait
echo "all experiments finished"
