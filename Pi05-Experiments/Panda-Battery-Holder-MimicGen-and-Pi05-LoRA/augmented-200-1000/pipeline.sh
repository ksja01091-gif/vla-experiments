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
bash run_milestones.sh >>milestones.log 2>&1 &
policy_worker=$!
echo "START verified collection $(date -Is)"
if [[ ! -f dataset1000.json ]]; then
    "$sim" collect_verified.py
fi
wait "$policy_worker"
echo "DONE all eight models $(date -Is)"
