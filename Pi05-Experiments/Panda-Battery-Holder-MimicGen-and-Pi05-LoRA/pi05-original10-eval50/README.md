# π0.5 LoRA · 증강 전 기준선

목표는 원본 10판을 학습한 π0.5가 새 배치에서 홀더를 옮길 수 있는지 보는 것이다. 이 실행의 [50판 기록·동영상](../../Panda-Battery-Holder-10-Original-Demos/)과 [팀 W&B](https://forge.coreweave.com/wandb/gist-infonet/xenoarm-proposal/runs/panda-holder-pi05-original10-s777-2k-v1)를 함께 보면 된다. GitHub 평가 영상은 왼쪽이 외부 카메라, 오른쪽이 손목 카메라다.

| 순서 | 파일 | 무엇을 하는가 |
| --- | --- | --- |
| 1 | [pi05_10_prepare.py](pi05_10_prepare.py) | 10판의 시드와 재생 성공, RGB·상태·행동 길이를 검사하고 학습 배열을 만든다. 정규화에 필요한 범위는 원본 시범에서 구한다. [입력 통계](train_stats.json) |
| 2 | [pi05_10_policy.py](pi05_10_policy.py) | 공식 기본 가중치를 불러오고 LoRA로 2,000회 업데이트한다. 추론할 때는 모델 출력을 시뮬레이터 행동 범위로 되돌린다. [학습 시간·가중치 목록](training.json) |
| 3 | [pi05_10_eval.py](pi05_10_eval.py) | 매 배치에서 현재 관찰로 모델을 호출하고, 앞 10개 행동을 실행한 후 다시 관찰한다. 시드마다 집기·들기·놓기와 두 카메라 영상을 기록한다. |
| 4 | [pi05_10_verify.py](pi05_10_verify.py) | BC-RNN과 홀더의 시작 XYZ가 같은지, 50개 영상의 실제 프레임 수가 기록과 맞는지 대조한다. |
| 5 | [pi05_10_track.py](pi05_10_track.py) | 학습 loss, 단계별 성공 수, 시드별 영상 표를 W&B에 기록한다. |

### 같은 실행을 재현하려면

시뮬레이터에는 Python 3.10, robosuite 1.4.0, MuJoCo 3.3.2, NumPy 1.26.4, h5py 3.16.0을 사용했다. 정책은 Linux Python 3.12, LeRobot `83883ae60a8e1682552b6853e4170c74d83a4525`와 A100을 사용했다. 시뮬레이터 프로세스와 정책 프로세스는 같은 기계에서 Unix 소켓으로 통신한다.

1. 새 실행 디렉터리에 [기본 모델](https://huggingface.co/lerobot/pi05_base)의 `model.safetensors`와 [PaliGemma 토크나이저](https://github.com/google-research/big_vision/blob/main/big_vision/configs/proj/paligemma/README.md)를 `base/`에 놓는다. 토크나이저 파일명은 `paligemma_tokenizer.model`이다. 모델 SHA-256은 `0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f`이다.
2. `manifest.json`, `sources/`, `rgb/`를 포함한 원본 10판 데이터 폴더를 준비한다. 위 준비 스크립트의 `sp-wheel.json`은 PyPI의 `https://pypi.org/pypi/sentencepiece/0.2.1/json` 응답이다. `python pi05_10_prepare.py <원본 폴더> <새 실행 디렉터리>`를 실행하면 훈련 배열과 토크나이저 라이브러리가 생긴다.
3. 새 실행 디렉터리를 작업 경로로 둔다. 정책 환경에서 `pi05_10_policy.py train`을 파이썬으로 실행하고, 학습이 끝나면 같은 경로에서 `pi05_10_policy.py serve`를 실행한다. `deps`를 정책의 `PYTHONPATH`에 추가한다. 평가용 터미널에서는 이 폴더의 상위에 있는 `simulator`를 `PYTHONPATH`에 추가하고 `pi05_10_eval.py`를 실행한다. 각 스크립트는 절대경로로 지정할 수 있다.
4. [HPC 실행 스크립트](pi05_10_run.sh)는 실제 사용한 프로젝트 디렉터리와 가상환경 배치를 가정한다. 다른 장비에서는 위 경로를 그 장비에 맞춘다. [윈도우 로그·영상 동기화 스크립트](pi05_10_mirror.ps1)는 호스트·키 경로를 실행 인자로 받는다.
