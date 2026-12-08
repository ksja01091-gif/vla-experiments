#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
mkdir -p regrasp
exec 7>>regrasp/early.lock
flock -n 7 || exit 0
source ../panda_holder_pi05_wide10_aug100_200_20261205/env.sh
src=../panda_holder_20src_regrasp_mimicgen_aug100_20261207
while [[ ! -s "$src/quality_report.json" || ! -s "$src/training_index.json" ]]; do
    sleep 20
done
[[ -s regrasp/split-100.json ]] || "$sim" collect_splits.py regrasp-first
