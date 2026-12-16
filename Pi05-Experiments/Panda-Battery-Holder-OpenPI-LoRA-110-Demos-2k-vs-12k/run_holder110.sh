#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
job=$PWD
scratch=$(cat scratch.path)
p="$scratch/openpi/.venv/bin/python"
base="$scratch/xa-runs/models/pi05_libero_pytorch"
repo=xenoarm_holder_audit/panda_centered10_aug100
export HF_LEROBOT_HOME="$scratch/lerobot-data" HF_HOME="$scratch/hf-cache" OPENPI_DATA_HOME="$scratch/openpi-cache"
export XENOARM_OPENPI_WORKDIR="$scratch/xa-runs/openpi" JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$job/xenoarm/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XA_WANDB_PROJECT=xenoarm-proposal WANDB_MODE=offline
while ! test -s openpi_export_verified.json || ! test -s "$base/model.safetensors"; do
    if ! test -s openpi_export_verified.json && flock -n export.lock true; then echo "EXPORT FAILED"; exit 2; fi
    if ! test -s "$base/model.safetensors" && flock -n setup.lock true; then echo "SETUP FAILED"; exit 2; fi
    sleep 20
done
flock setup.lock true
grep -q 'loaded' setup.log || test -s "$base/model.safetensors"
common=(--backbone pi05 --base "$base" --dataset "$repo" --robot panda --shots 110 --rank 32 --alpha 32 --steps 12000 --batch-size 32 --warmup 200 --lr 5e-5 --seed 777 --gpus 0 --micro-batch auto --num-workers 2 --workdir "$XENOARM_OPENPI_WORKDIR" --output "$job/runs")
exec 8>> ../panda_can_scripted_molmoact2_20261126/run-gpu.lock
flock 8
echo "ONE BATCH CHECK"
"$p" -u train_holder110.py "${common[@]}" --probe-only --probe-steps 1
echo "ONE BATCH PASSED"
echo "TRAIN 12000"
"$p" -u train_holder110.py "${common[@]}"
run=$(find "$job/runs" -mindepth 2 -maxdepth 2 -type d -name seed777 -print -quit)
test -s "$run/step2000/lora.safetensors" && test -s "$run/lora.safetensors"
for steps in 2000 12000; do
    stage="$job/eval/step$steps"
    mkdir -p "$stage"
    lora="$run"
    if [ "$steps" = 2000 ]; then lora="$run/step2000"; fi
    port=$("$p" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
    "$p" -u serve_holder110.py --backbone pi05 --base "$base" --lora "$lora" --dataset "$repo" --action-space ee_delta_si --compile-mode none --host 127.0.0.1 --port "$port" --no-warm-up > "$stage/server.log" 2>&1 &
    spid=$!
    trap 'kill "$spid" 2>/dev/null || true' EXIT
    for _ in $(seq 1 400); do
        kill -0 "$spid" || { echo "EVAL SERVER FAILED"; exit 2; }
        if curl -fsS "http://127.0.0.1:$port/healthz" >/dev/null 2>&1; then break; fi
        sleep 2
    done
    curl -fsS "http://127.0.0.1:$port/healthz" >/dev/null
    echo "EVAL $steps"
    (
        cd "$job/../panda_holder_pi05_centered10_aug100_2k_20261208"
        source ../panda_holder_pi05_wide10_aug100_200_20261205/env.sh
        client=$(find "$scratch/openpi/packages/openpi-client" -type d -name openpi_client -print -quit)
        websockets=$(find "$scratch/openpi/.venv/lib" -type d -name websockets -print -quit)
        # Use pure-Python client packages from OpenPI if absent in the simulator env.
        export PYTHONPATH="$PYTHONPATH:$job/xenoarm/src:$job/../panda_holder_pi05_aug100_8k16k_20261206/step50000:$(dirname "$client")"
        export HOLDER_EVAL_PORT="$port"
        cd "$stage"
        "$sim" -u "$job/eval_holder110.py"
    )
    kill "$spid" 2>/dev/null || true
    wait "$spid" || true
    trap - EXIT
done
"$p" -u verify_eval_holder110.py
echo "COMPLETE"
