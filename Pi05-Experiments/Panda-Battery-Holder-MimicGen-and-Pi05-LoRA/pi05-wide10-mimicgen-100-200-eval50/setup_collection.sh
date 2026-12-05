#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
exec 7>>collect.lock
flock -n 7 || exit 0
project=$(dirname "$PWD")
old=$project/holder_pi05_mimicgen_paired1000_20261203
cp "$old/pilot.py" "$old/collect_verified.py" .
source "$old/env.sh"
export HOLDER_SOURCE="$project/panda_holder_wide10_20261205_v1/dataset/mimicgen_sources.hdf5"
export HOLDER_WORKERS=8
"$sim" -u collect_nested.py
