#!/bin/bash
set -e
cd "$(dirname "$0")"
job=$PWD
cd ../panda_holder_pi05_centered10_aug100_2k_20261208
source ../panda_holder_pi05_wide10_aug100_200_20261205/env.sh
cd "$job"
export PYTHONPATH="$PYTHONPATH:$job/xenoarm/src"
"$sim" -u convert_observations.py
