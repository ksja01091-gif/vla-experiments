#!/usr/bin/env bash
# Backfill diagnostics separately; the official 50 episodes stay in their original directory.
set -Eeuo pipefail
cd "$(dirname "$0")"
root=$PWD
source ./env.sh
model=$root/pi05_aug200_rank32
out=$root/diagnostic_replay_aug200_r32
mkdir -p "$out"
cd "$out"
exec 8>>diag.lock
flock -n 8 || exit 0
if [[ -f matched_diagnoses.json ]]; then exit 0; fi
for file in base train_stats.json adapter.pt; do
    [[ -e "$file" ]] || ln -s "$model/$file" "$file"
done
if [[ ! -f results.json ]]; then
    exec 9>>"$project/panda_can_scripted_molmoact2_20261126/run-gpu.lock"
    flock 9
    [[ ! -f socket.txt ]] || mv socket.txt "socket.previous.$(date +%s)"
    PYTHONPATH="$model/deps" "$trainer" "$model/pi05_10_policy.py" serve >server.log 2>&1 &
    server=$!
    trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
    for ((i=0; i<600; i++)); do
        [[ -s socket.txt ]] && break
        kill -0 "$server"
        sleep 2
    done
    [[ -s socket.txt && -S $(cat socket.txt) ]]
    PYTHONPATH="$holder/overlay" "$sim" "$root/eval_pi05_stages.py"
    kill "$server"
    wait "$server" || true
    trap - EXIT
    flock -u 9
fi
"$sim" "$root/match_replay.py" "$model" "$out"
