#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
exec 8>>matrix.lock
flock -n 8 || exit 0
source ../panda_holder_pi05_wide10_aug100_200_20261205/env.sh
export TRAINER="$trainer" HOLDER_WORKERS=3 TZ=Asia/Seoul
export PYTHONPATH="$PWD:$PYTHONPATH"
"$sim" common.py
trap 'echo "Pipeline exited at line $LINENO ($?)"' ERR
run_collect() (
    group=$1
    if [[ "$group" == centered ]]; then
        flock centered/sources.lock "$sim" -u center_sources.py || return $?
    elif [[ "$group" == regrasp ]]; then
        src=../panda_holder_20src_regrasp_mimicgen_aug100_20261207
        while [[ ! -s "$src/quality_report.json" || ! -s "$src/training_index.json" ]]; do
            if flock -n "$src/full.lock" true; then
                echo "First 100 regrasp inputs unavailable; see $src/augment-fixed.log"
                return 1
            fi
            sleep 20
        done
    fi
    "$sim" -u collect_splits.py "$group"
)
collect_all() (
    for group in standard centered regrasp; do
        mkdir -p "$group"
        if [[ ! -s "$group/split-500.json" ]]; then
            if ! run_collect "$group" >>"$group/collect.log" 2>&1; then
                date >"$group/generation_failed"
                echo "$group collection failed; see $group/collect.log"
                continue
            fi
        fi
    done
    date >collection_finished
)
collect_all &
collector=$!
bash early_regrasp.sh &
"$sim" -u schedule.py
wait "$collector"
