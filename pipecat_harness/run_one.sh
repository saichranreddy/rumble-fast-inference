#!/bin/bash
C=$1; N=$2
cd "$(dirname "$0")/../stt-benchmark"
( while true; do echo "$(date +%s) $(cut -d' ' -f1 /proc/loadavg)"; sleep 5; done ) > ../load_c$C.log &
LP=$!
.venv/bin/stt-benchmark run --services reson8_rumble_2_flash --limit $N --concurrency $C --no-skip-existing > ../run_c$C.log 2>&1
kill $LP
R=$(ls -d stt_benchmark_data/eval_runs/*/ | tail -1)
L=$(awk '{s+=$2; if($2>m)m=$2} END{printf "load avg %.1f max %.1f (11 cores)", s/NR, m}' ../load_c$C.log)
echo "CONC $C | $(../.venv/bin/python ../pipecat_harness/run_stats.py $R) | $L | run $R" | tee -a ../sweep_results.txt
echo "DONE_C$C" >> ../sweep_results.txt
