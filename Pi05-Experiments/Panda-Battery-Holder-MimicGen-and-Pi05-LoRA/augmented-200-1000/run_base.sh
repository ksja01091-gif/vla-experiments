#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
root=$PWD
source ./env.sh
ref=$project/holder_pi05_10demo
out=$root/pi05_base
mkdir -p "$out"
cd "$out"
exec 8>>run.lock
flock -n 8 || exit 0
if [[ -f results.json ]]; then exit 0; fi
for name in base train_stats.json; do
    [[ -e "$name" ]] || ln -s "$ref/$name" "$name"
done
echo "Queued base evaluation, 0 updates, training-set interface bounds from 10 sources"
exec 9>>"$project/panda_can_scripted_molmoact2_20261126/run-gpu.lock"
flock 9
if [[ -f socket.txt ]]; then mv socket.txt "socket.previous.$(date +%s)"; fi
PYTHONPATH="$ref/deps" "$trainer" "$root/pi05_10_policy.py" serve-base >server.log 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
for ((i=0; i<600; i++)); do
    [[ -s socket.txt ]] && break
    kill -0 "$server"
    sleep 2
done
[[ -s socket.txt && -S $(cat socket.txt) ]]
PYTHONPATH="$holder/overlay" "$sim" "$ref/pi05_10_eval.py"
