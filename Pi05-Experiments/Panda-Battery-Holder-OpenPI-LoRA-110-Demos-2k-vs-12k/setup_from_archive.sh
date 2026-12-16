set -e
mkdir -p /home/jovyan/projects/xenoarm_molmoact2_5f1efe4/panda_holder_centered_openpi_110
cd /home/jovyan/projects/xenoarm_molmoact2_5f1efe4/panda_holder_centered_openpi_110
test -f scratch.path || mktemp -d /dev/shm/jovyan-holder110.XXXXXXXX > scratch.path
scratch=$(cat scratch.path)
test -d "$scratch"
test -f xenoarm/experiments/wp1_holder_k60/results.json
mkdir -p xenoarm/.external "$scratch/xa-runs"
if ! test -e xenoarm/.external/openpi; then ln -s "$scratch/openpi" xenoarm/.external/openpi; fi
if ! test -d "$scratch/openpi/.git"; then GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/Physical-Intelligence/openpi.git "$scratch/openpi"; fi
sim=/home/jovyan/projects/xenoarm_molmoact2_5f1efe4/panda_holder_centered_openpi_110/../source/.venv/bin/python
"$sim" -m pip install --no-cache-dir --target "$scratch/uv-tools" uv
export PATH="$scratch/uv-tools/bin:$PATH" UV_CACHE_DIR="$scratch/uv-cache" UV_PYTHON_INSTALL_DIR="$scratch/uv-python"
export OPENPI_DATA_HOME="$scratch/openpi-cache" HF_HOME="$scratch/hf-cache" XA_RUNS="$scratch/xa-runs"
export XA_ENV=/dev/null XA_WANDB_REQUIRED=0
bash xenoarm/scripts/server/xa.sh setup-pi05 pi05_libero
