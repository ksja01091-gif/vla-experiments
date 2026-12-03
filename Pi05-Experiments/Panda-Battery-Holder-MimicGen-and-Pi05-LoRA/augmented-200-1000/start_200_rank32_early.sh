#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
root=$PWD
source ./env.sh
exec 7>>early_200_rank32.lock
flock -n 7 || exit 0
trap 'echo "STOP early training line=$LINENO status=$? $(date -Is)"' ERR
echo "Preparing the frozen 200-demo subset $(date -Is)"
"$sim" prepare.py 200
out="$root/pi05_aug200_rank32"
cd "$out"
exec 9>>"$project/panda_can_scripted_molmoact2_20261126/run-gpu.lock"
flock 9
if [[ ! -f training.json ]]; then
    echo "Training started $(date -Is). See $out/run.log"
    PYTHONPATH="$out/deps" "$trainer" pi05_10_policy.py train >>run.log 2>&1
fi
echo "Training complete $(date -Is); the main pipeline will use this checkpoint for evaluation."
