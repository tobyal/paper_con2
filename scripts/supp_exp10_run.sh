#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
O=results/supplementary/exp10_efficiency
mkdir -p "$O/monitor" "$O/runs"
PY=${PY:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [ -e "$O/runs/gpu0/environment.json" ] || [ -e "$O/runs/single0/environment.json" ]; then
    echo "Recorded timings already exist. Use supp_exp10_summarize.py to rebuild tables." >&2
    exit 1
fi
if [ ! -f "$O/runs/cpu.csv" ]; then
    "$PY" -u scripts/supp_exp10_cpu.py > "$O/monitor/cpu.log" 2>&1
fi
nvidia-smi pmon -s u -o T -d 3 > "$O/monitor/active.log" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
jobs=()
for i in 0 1 2 3; do
    uuid=$(nvidia-smi -i "$i" --query-gpu=uuid --format=csv,noheader)
    CUDA_VISIBLE_DEVICES="$uuid" "$PY" -u scripts/supp_exp10_efficiency.py --gpu "$i" > "$O/monitor/gpu$i.log" 2>&1 &
    jobs+=("$!")
    echo "$i ${jobs[-1]}" >> "$O/monitor/workers.txt"
done
rc=0
for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
echo "worker exit code $rc"
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
CUDA_VISIBLE_DEVICES="$uuid" "$PY" -u scripts/supp_exp10_efficiency.py --gpu 0 --single > "$O/monitor/single0.log" 2>&1
"$PY" scripts/supp_exp10_load.py
"$PY" scripts/supp_exp10_summarize.py
"$PY" scripts/supp_exp10_verify.py
"$PY" scripts/supp_exp10_report.py
