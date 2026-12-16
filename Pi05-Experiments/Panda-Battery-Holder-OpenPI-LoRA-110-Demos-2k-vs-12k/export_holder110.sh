#!/bin/bash
set -e
cd "$(dirname "$0")"
scratch=$(cat scratch.path)
export HF_LEROBOT_HOME="$scratch/lerobot-data" HF_HOME="$scratch/hf-cache"
export PYTHONPATH="$PWD/xenoarm/src" OPENPI_DATA_HOME="$scratch/openpi-cache"
export UV_CACHE_DIR="$scratch/uv-cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p="$scratch/openpi/.venv/bin/python"
until "$p" -c "import lerobot.common.datasets.lerobot_dataset" >/dev/null 2>&1; do
  if flock -n setup.lock true; then echo "OpenPI setup stopped before LeRobot v2 import"; exit 2; fi
  sleep 15
done
"$scratch/uv-tools/bin/uv" pip install --python "$p" h5py
test -s observations110/manifest.json
"$p" -u export_holder110_openpi.py
