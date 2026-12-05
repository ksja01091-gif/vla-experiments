#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
root=$PWD
prior=$(dirname "$root")/holder_pi05_mimicgen_paired1000_20261203
source "$prior/env.sh"
exec 7>>train-eval.lock
flock -n 7 || exit 0
trap 'echo "ERROR line=$LINENO status=$? $(date -Is)"' ERR
"$sim" adapt_protocol.py
cp "$prior/eval_pi05_stages.py" "$prior/failure_stages.py" .
for n in 100 200; do
    echo "WAIT dataset=$n $(date -Is)"
    while [[ ! -s "dataset$n.json" ]]; do sleep 15; done
    "$sim" prepare.py "$n"
    out="$root/pi05_aug${n}_rank32"
    ln -sfn "$root/failure_stages.py" "$out/failure_stages.py"
    (
        cd "$out"
        exec 9>>"$project/panda_can_scripted_molmoact2_20261126/run-gpu.lock"
        flock 9
        if [[ ! -f training.json ]]; then
            echo "TRAIN $(date -Is)"
            PYTHONPATH="$out/deps" "$trainer" pi05_10_policy.py train
        fi
        if [[ ! -f results.json ]]; then
            echo "EVALUATE seeds=0..49 $(date -Is)"
            if [[ -f socket.txt ]]; then mv socket.txt "socket.previous.$(date +%s)"; fi
            PYTHONPATH="$out/deps" "$trainer" pi05_10_policy.py serve >server.log 2>&1 &
            server=$!
            trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
            for ((i=0; i<300; i++)); do
                [[ -s socket.txt ]] && break
                kill -0 "$server"
                sleep 2
            done
            [[ -S $(cat socket.txt) ]]
            PYTHONPATH="$holder/overlay" "$sim" pi05_10_eval.py
        fi
    ) >> "$out/run.log" 2>&1
    "$sim" summarize.py "$n" 32
done
"$sim" compare.py
echo "DONE $(date -Is)"
