#!/usr/bin/env bash
# On the W&B-authenticated workstation, mirror only progress, metrics and evaluation videos.
set -euo pipefail
remote=${1:?remote host and absolute experiment path}
mirror=${2:?local output directory}
sdk=${3:?path to W&B python}
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$mirror"
exec 8>>"$mirror/mirror.lock"
flock -n 8 || exit 0
cd "$mirror"
cp "$here/track.py" .
until rsync --blocking-io --timeout=40 -rt --delay-updates --include='/pilot_matched/' --include='/pilot_matched/*.json' --exclude='*' "$remote/" ./; do sleep 30; done
"$sdk" -u track.py generation >>wandb-live.log 2>&1 &
generation=$!
"$sdk" -u track.py policies >>wandb-policies.log 2>&1 &
policies=$!
trap 'kill "$generation" "$policies" 2>/dev/null || true' EXIT
while kill -0 "$generation" 2>/dev/null || kill -0 "$policies" 2>/dev/null; do
    rsync --blocking-io --timeout=90 -rt --delay-updates \
        --include='/pilot_matched/' --include='/pilot_matched/*.json' \
        --include='/pilot_results.json' --include='/progress.json' --include='/dataset*.json' \
        --include='/comparison.json' --include='/paired_*.json' \
        --include='/pi05_aug*/' --include='/pi05_aug*/history.jsonl' \
        --include='/pi05_aug*/episodes/' --include='/pi05_aug*/episodes/*.json' \
        --include='/pi05_aug*/videos/' --include='/pi05_aug*/videos/*.mp4' \
        --include='/pi05_aug*/verified_summary.json' --include='/pi05_aug*/eval50.csv' --exclude='*' "$remote/" ./ || true
    sleep 30
done
wait "$generation"
wait "$policies"
