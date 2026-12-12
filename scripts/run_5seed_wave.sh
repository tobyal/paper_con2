#!/usr/bin/env bash
set -e
cd /mnt/sda/ubuntu/lkx/papers/paper_con2
PY=/mnt/sda/ubuntu/anaconda3/envs/lkx_torch2.1/bin/python
BASE_OUT=/mnt/sda/ubuntu/lkx/papers/paper_con2/results/baselines
SENSE_OUT=/mnt/sda/ubuntu/lkx/papers/paper_con2/results/final_main

run_worker() {
  local GPU=$1
  shift
  for pair in "$@"; do
    local DS="${pair%%:*}"
    local SD="${pair#*:}"
    if [ ! -f "$SENSE_OUT/SENSE_MoE_${DS}_seed${SD}.json" ]; then
      $PY scripts/run_invmoe_v3.py --dataset "$DS" --seed "$SD" --gpu "$GPU" --out_dir "$SENSE_OUT" --tag SENSE_MoE --fuse_mode prob >> "logs/wave_gpu${GPU}.log" 2>&1
    fi
    if [ ! -f "$BASE_OUT/baselines_${DS}_seed${SD}.json" ]; then
      $PY scripts/run_baselines.py --dataset "$DS" --seed "$SD" --gpu "$GPU" --out_dir "$BASE_OUT" >> "logs/wave_gpu${GPU}.log" 2>&1
    fi
  done
}

rm -f logs/wave_gpu*.log
# 24 (dataset, seed) pairs evenly sharded across 6 workers on GPUs 1, 2, 3!
run_worker 1 unsw_nb15:100 unsw_nb15:202 unsw_nb15:303 unsw_nb15:404 &
P1=$!
run_worker 1 bot_iot:100 bot_iot:202 bot_iot:303 bot_iot:404 &
P2=$!
run_worker 2 ton_iot:100 ton_iot:202 ton_iot:303 ton_iot:404 &
P3=$!
run_worker 2 cic_infiltration:100 cic_infiltration:202 cic_infiltration:303 cic_infiltration:404 &
P4=$!
run_worker 3 cic_ids2018:100 cic_ids2018:202 cic_ids2018:303 cic_ids2018:404 &
P5=$!
run_worker 3 ton_iot_crossday:100 ton_iot_crossday:202 ton_iot_crossday:303 ton_iot_crossday:404 &
P6=$!

wait $P1 $P2 $P3 $P4 $P5 $P6
echo "=== ALL 5 SEEDS x 6 DATASETS (BASELINES + SENSE-MoE) COMPLETE ==="
ls -1 "$SENSE_OUT"/SENSE_MoE_*.json | wc -l
ls -1 "$BASE_OUT"/baselines_*.json | wc -l
