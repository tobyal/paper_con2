#!/usr/bin/env bash
set -e
cd /mnt/sda/ubuntu/lkx/papers/paper_con2
PY=/mnt/sda/ubuntu/anaconda3/envs/lkx_torch2.1/bin/python
OUT=/mnt/sda/ubuntu/lkx/papers/paper_con2/results/final_ablations
mkdir -p "$OUT"

# 9 single-variable ablations across 4 diverse datasets (cic_infiltration, bot_iot, ton_iot_crossday, unsw_nb15) x 3 seeds (42, 100, 202)!
run_abl_ds() {
  local GPU=$1
  local DS=$2
  for SD in 42 100 202; do
    for spec in \
      "wo_Flow:--no_flow" \
      "wo_Phys:--no_phys" \
      "wo_Rel:--no_rel" \
      "wo_Topo:--no_topo" \
      "wo_ShiftSensor:--no_shift_sensor" \
      "wo_EdgeOOD:--no_edge_ood" \
      "wo_ValPrior:--no_val_prior" \
      "wo_TempCal:--no_temp_cal" \
      "wo_S1Aug:--no_s1_aug"; do
      local TAG="${spec%%:*}"
      local FLAG="${spec#*:}"
      if [ ! -f "$OUT/${TAG}_${DS}_seed${SD}.json" ]; then
        $PY scripts/run_invmoe_v3.py --dataset "$DS" --seed "$SD" --gpu "$GPU" --out_dir "$OUT" --tag "$TAG" --fuse_mode prob $FLAG >> "logs/abl_${DS}.log" 2>&1
      fi
    done
  done
}

rm -f logs/abl_*.log
run_abl_ds 1 cic_infiltration &
P1=$!
run_abl_ds 2 bot_iot &
P2=$!
run_abl_ds 3 ton_iot_crossday &
P3=$!
run_abl_ds 1 unsw_nb15 &
P4=$!

wait $P1 $P2 $P3 $P4
echo "=== ALL 9-FACTOR ABLATIONS (4 DATASETS x 3 SEEDS) COMPLETE ==="
ls -1 "$OUT"/*.json | wc -l
