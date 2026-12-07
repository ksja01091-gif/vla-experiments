#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source ../panda_holder_pi05_wide10_aug100_200_20261205/env.sh
export PYTHONPATH="$PWD:../panda_holder_wide10_20261205_v1:$PYTHONPATH"
flock -n collect.lock "$sim" -u collect20.py >source-fixed.log 2>&1
flock -n augment.lock "$sim" -u augment100.py >augment-fixed.log 2>&1
flock -n package.lock "$sim" -u package_data.py >quality-fixed.log 2>&1
"$sim" preview.py
