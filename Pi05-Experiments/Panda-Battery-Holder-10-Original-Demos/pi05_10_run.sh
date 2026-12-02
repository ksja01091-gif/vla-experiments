#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
run=$PWD
project=$(dirname "$run")
trainer=$project/source/.external/lerobot/.venv/bin/python
sim=$project/source/.venv/bin/python
holder=$project/panda_battery_holder_mimicgen_lora_20261126
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
exec 8>>run.lock
flock -n 8 || exit 0
printf '%s\n' 'Checking the pretrained checkpoint'
for ((i=0; i<720; i++)); do
    [[ $(stat -c %s base/model.safetensors) == 14467165872 ]] && break
    sleep 5
done
echo "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f  base/model.safetensors" | sha256sum -c -
exec 9>>"$project/panda_can_scripted_molmoact2_20261126/run-gpu.lock"
flock 9
if [[ ! -f training.json ]]; then
    PYTHONPATH="$run/deps" "$trainer" pi05_10_policy.py train
fi
if [[ ! -f results.json ]]; then
    rm -f socket.txt
    PYTHONPATH="$run/deps" "$trainer" pi05_10_policy.py serve >server.log 2>&1 &
    server=$!
    trap 'kill "$server" 2>/dev/null || true' EXIT
    for ((i=0; i<240; i++)); do
        [[ -s socket.txt ]] && break
        kill -0 "$server"
        sleep 2
    done
    [[ -S $(cat socket.txt) ]]
    PYTHONPATH="$holder/overlay" "$sim" pi05_10_eval.py
fi
