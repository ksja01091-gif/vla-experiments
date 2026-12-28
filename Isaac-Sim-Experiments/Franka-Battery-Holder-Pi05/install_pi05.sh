#!/bin/bash
# π0.5 학습용 새 방(conda 환경)을 우리 miniconda 안에 만들고, 모델 받기
# 만드는 곳: ~/jungwon/miniconda3/envs/pi05, ~/jungwon/pi05  (여기 말고는 안 건드림)
set -eo pipefail
trap 'echo "멈춤: $LINENO 번째 줄에서 문제가 생김"' ERR
unset PYTHONPATH
export PYTHONNOUSERSITE=1               # 다른 사람이 깐 프로그램이 섞이지 않게
CONDA=~/jungwon/miniconda3
ROOM=$CONDA/envs/pi05                   # 새 방
HOME5=~/jungwon/pi05                    # 모델을 둘 폴더
export HF_HOME=$HOME5/hf                # 받는 중인 파일도 우리 폴더에
mkdir -p $HOME5/base

echo "[1/5] 새 방 만들기"
[ -x $ROOM/bin/python ] || $CONDA/bin/conda create -y -q -n pi05 \
    --override-channels -c conda-forge python=3.12 pip

echo "[2/5] 학습 프로그램 깔기 (제일 오래 걸림)"
$ROOM/bin/python -m pip install --no-cache-dir -q \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" \
    "lerobot[pi]==0.7.1" "peft==0.21.2"

echo "[3/5] π0.5 모델 받기 (14.5 GB)"
$ROOM/bin/hf download lerobot/pi05_base model.safetensors config.json \
    --local-dir $HOME5/base > /dev/null
[ -s $HOME5/base/paligemma_tokenizer.model ] || curl -fsSL -o $HOME5/base/paligemma_tokenizer.model \
    https://storage.googleapis.com/big_vision/paligemma_tokenizer.model

echo "[4/5] 모델이 안 깨졌는지 검사"
echo "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f  $HOME5/base/model.safetensors" | sha256sum -c -

echo "[5/5] GPU와 프로그램이 잘 맞는지 검사"
$ROOM/bin/python - <<'EOF'
import torch, sentencepiece, peft, lerobot
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
x = torch.randn(1000, 1000, device='cuda', dtype=torch.bfloat16)
assert torch.isfinite(x @ x).all()
print('GPU:', torch.cuda.get_device_name(0), ' torch', torch.__version__,
    ' lerobot', lerobot.__version__, ' peft', peft.__version__)
EOF
echo "설치 끝! 모두 잘 됨"
