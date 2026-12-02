#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
root=$PWD
source ./env.sh
exec 8>>pipeline.lock
flock -n 8 || exit 0
trap 'echo "STOP line=$LINENO status=$? $(date -Is)"' ERR
echo "START paired generation $(date -Is)"
if [[ ! -f pilot_results.json ]]; then
    "$sim" pilot.py
fi
cat pilot_results.json
echo "START verified collection $(date -Is)"
if [[ ! -f dataset1000.json ]]; then
    "$sim" collect_verified.py
fi
echo "START policy comparisons $(date -Is)"
for size in 200 1000; do
    "$sim" prepare.py "$size"
    for rank in 32 64; do
        out="$root/pi05_aug${size}_rank${rank}"
        echo "RUN aug=$size rank=$rank $(date -Is) log=$out/run.log"
        (
            cd "$out"
            exec 9>>"$project/panda_can_scripted_molmoact2_20261126/run-gpu.lock"
            flock 9
            if [[ ! -f training.json ]]; then
                PYTHONPATH="$out/deps" "$trainer" pi05_10_policy.py train
            fi
            if [[ ! -f results.json ]]; then
                [[ ! -f socket.txt ]] || mv socket.txt "socket.previous.$(date +%s)"
                PYTHONPATH="$out/deps" "$trainer" pi05_10_policy.py serve >server.log 2>&1 &
                server=$!
                trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
                for ((i=0; i<240; i++)); do
                    [[ -s socket.txt ]] && break
                    kill -0 "$server"
                    sleep 2
                done
                [[ -S $(cat socket.txt) ]]
                PYTHONPATH="$holder/overlay" "$sim" pi05_10_eval.py
            fi
            cat results.json
        ) >>"$out/run.log" 2>&1
        "$sim" summarize.py "$size" "$rank"
    done
done
echo "DONE all four models $(date -Is)"
