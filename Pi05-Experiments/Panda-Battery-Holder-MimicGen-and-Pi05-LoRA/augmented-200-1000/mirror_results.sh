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
until rsync --timeout=40 -rt --delay-updates --include='/pilot_matched/' --include='/pilot_matched/*.json' --exclude='*' "$remote/" ./; do sleep 30; done
"$sdk" -u track.py >wandb-live.log 2>&1 &
tracker=$!
trap 'kill "$tracker" 2>/dev/null || true' EXIT
while kill -0 "$tracker" 2>/dev/null; do
    rsync --timeout=90 -rt --delay-updates \
        --include='/pilot_matched/' --include='/pilot_matched/*.json' \
        --include='/pilot_results.json' --include='/progress.json' --include='/dataset1000.json' \
        --include='/pi05_aug*/' --include='/pi05_aug*/history.jsonl' \
        --include='/pi05_aug*/episodes/' --include='/pi05_aug*/episodes/*.json' \
        --include='/pi05_aug*/videos/' --include='/pi05_aug*/videos/*.mp4' \
        --include='/pi05_aug*/verified_summary.json' --exclude='*' "$remote/" ./ || true
    sleep 30
done
wait "$tracker"
