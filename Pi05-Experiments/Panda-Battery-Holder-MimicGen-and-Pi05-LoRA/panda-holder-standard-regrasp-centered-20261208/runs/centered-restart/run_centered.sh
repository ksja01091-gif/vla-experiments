#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
exec 9>>centered-run.lock
flock -n 9 || exit 0
source ../panda_holder_pi05_wide10_aug100_200_20261205/env.sh
export TRAINER="$trainer" HOLDER_WORKERS=2 TZ=Asia/Seoul
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "$(date -Is) SOURCES"
nice -n 10 "$sim" -u center_sources.py
echo "$(date -Is) AUGMENTATION"
nice -n 10 "$sim" -u collect_splits.py centered
echo "$(date -Is) WAITING_FOR_GPU"
"$sim" -u train_eval.py centered 100
echo "$(date -Is) VERIFIED"
