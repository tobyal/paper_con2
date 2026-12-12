#!/usr/bin/env bash
set -e
cd /mnt/sda/ubuntu/lkx/papers/paper_con2
PY=/mnt/sda/ubuntu/anaconda3/envs/lkx_torch2.1/bin/python
OUT=/mnt/sda/ubuntu/lkx/papers/paper_con2/results/final_ablations
mkdir -p "$OUT"

run_abl_worker() {
  local GPU=$1
  local LOG=$2
  shift 2
  for job in "$@"; do
    IFS=':' read -r DS SD TAG FLAG <<< "$job"
    if [ ! -f "$OUT/${TAG}_${DS}_seed${SD}.json" ]; then
      $PY scripts/run_invmoe_v3.py --dataset "$DS" --seed "$SD" --gpu "$GPU" --out_dir "$OUT" --tag "$TAG" --fuse_mode prob "$FLAG" >> "$LOG" 2>&1
    fi
  done
}

rm -f logs/abl_w*.log
SPECS=(
  "wo_Flow:--no_flow"
  "wo_Phys:--no_phys"
  "wo_Rel:--no_rel"
  "wo_Topo:--no_topo"
  "wo_ShiftSensor:--no_shift_sensor"
  "wo_EdgeOOD:--no_edge_ood"
  "wo_ValPrior:--no_val_prior"
  "wo_TempCal:--no_temp_cal"
  "wo_S1Aug:--no_s1_aug"
)
# Build all 108 jobs (4 datasets x 3 seeds x 9 ablations) and round-robin shard across 6 workers (2 per GPU 1,2,3)!
W1=(); W2=(); W3=(); W4=(); W5=(); W6=()
idx=0
for DS in cic_infiltration bot_iot ton_iot_crossday unsw_nb15; do
  for SD in 42 100 202; do
    for sp in "${SPECS[@]}"; do
      job="${DS}:${SD}:${sp}"
      case $((idx % 6)) in
        0) W1+=("$job") ;;
        1) W2+=("$job") ;;
        2) W3+=("$job") ;;
        3) W4+=("$job") ;;
        4) W5+=("$job") ;;
        5) W6+=("$job") ;;
      esac
      idx=$((idx + 1))
    done
  done
done

run_abl_worker 1 logs/abl_w1.log "${W1[@]}" &
P1=$!
run_abl_worker 1 logs/abl_w2.log "${W2[@]}" &
P2=$!
run_abl_worker 2 logs/abl_w3.log "${W3[@]}" &
P3=$!
run_abl_worker 2 logs/abl_w4.log "${W4[@]}" &
P4=$!
run_abl_worker 3 logs/abl_w5.log "${W5[@]}" &
P5=$!
run_abl_worker 3 logs/abl_w6.log "${W6[@]}" &
P6=$!

wait $P1 $P2 $P3 $P4 $P5 $P6
echo "=== ALL 108 ABLATION RUNS COMPLETE ==="
ls -1 "$OUT"/*.json | wc -l
