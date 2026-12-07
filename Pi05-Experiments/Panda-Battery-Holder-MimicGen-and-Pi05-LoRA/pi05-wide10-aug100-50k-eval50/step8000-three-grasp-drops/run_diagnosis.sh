#!/usr/bin/env bash
set -euo pipefail
job=$(pwd)
source ../holder_pi05_mimicgen_paired1000_20261203/env.sh
cd "$job"
ref="$project/panda_holder_pi05_aug100_8k16k_20261206/step8000"
lock="$project/panda_can_scripted_molmoact2_20261126/run-gpu.lock"
addr="/tmp/pi05-slip-8k-$(id -u)-$$.sock"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "Waiting for the running 50k job to release its GPU lock"
(
  flock -x 9
  echo "8k diagnostic acquired GPU lock $(date -Is)"
  PYTHONPATH="$ref/deps:$ref" "$trainer" -u diagnostic_policy.py "$ref" "$addr" > policy.log 2>&1 &
  policy_pid=$!
  trap 'kill "$policy_pid" 2>/dev/null || true' EXIT
  for i in {1..180}; do
    test -S "$addr" && break
    kill -0 "$policy_pid"
    sleep 2
  done
  test -S "$addr"
  for seed in 1 38 39; do
    if ! test -s "model-$seed.npz"; then
      PYTHONPATH="$holder/overlay" "$sim" -u replay.py model "$seed" "$ref" "$addr"
    fi
  done
) 9<>"$lock"
echo "GPU released; testing three paired interventions with CPU physics"
for seed in 1 38 39; do
  CUDA_VISIBLE_DEVICES='' PYTHONPATH="$holder/overlay" "$sim" -u replay.py cpu "$seed" "$ref"
done
echo "complete $(date -Is)"
