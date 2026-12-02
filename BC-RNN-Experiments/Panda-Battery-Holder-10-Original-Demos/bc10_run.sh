#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "$0")" && pwd)
project=${HOLDER_PROJECT:-$(dirname "$run")}
holder=${HOLDER_ENV:-$project/panda_battery_holder_mimicgen_lora_20261126}
sim=${SIM_PYTHON:-$project/source/.venv/bin/python}
trainer=${TRAIN_PYTHON:-$HOME/.venv/torch2.3.0-py3.11-cuda12.1/bin/python}
dataset=${HOLDER_DATASET:-$holder/scripted_holder10_20261202_o5zKwF/fresh/dataset}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
exec 9>>"${HOLDER_GPU_LOCK:-$project/panda_can_scripted_molmoact2_20261126/run-gpu.lock}"
flock 9
if [[ ! -f "$run/data/training_manifest.json" ]]; then
    "$sim" "$run/bc10_prepare.py" "$dataset" "$run/data"
fi
if [[ ! -f "$run/training.json" ]]; then
    if ! "$trainer" -c 'import termcolor' >/dev/null 2>&1 && [[ ! -e "$run/termcolor" ]]; then
        local_termcolor="$project/source/.external/lerobot/.venv/lib/python3.12/site-packages/termcolor"
        [[ -d "$local_termcolor" ]] && ln -s "$local_termcolor" "$run/termcolor"
    fi
    PYTHONPATH="$holder/vendor/robomimic:$holder/vendor/deps" "$trainer" "$run/bc10_train.py" "$run/data" "$run"
fi
PYTHONPATH="$holder/overlay" "$sim" "$run/bc10_eval.py" "$run"
"$sim" "$run/bc10_verify.py" "$run"
