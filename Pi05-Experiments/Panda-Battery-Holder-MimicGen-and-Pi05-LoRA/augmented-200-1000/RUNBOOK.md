# Panda 배터리 홀더 실험 재현 안내

팀 저장소는 `infonet-gist/XenoArm`, 브랜치는 `feat/jungwon-molmoact7b-and-molmoact2`이다. 이 안내의 실험 코드 기준 커밋은 `064da59ee2c0bd57a33f3228872926d0b1c5579f`이다. 모델은 `lerobot/pi05_base`이다.

## 환경과 데이터

| 단계 | 실제 설정과 코드 |
|---|---|
| MuJoCo 환경 | 고정된 Panda가 테이블 두 개 사이에서 배터리 홀더 1개를 반대 테이블로 옮긴다. 외부·손목 RGB 각각 128×128, 관절·집게 상태 9값, 행동은 말단 위치 변화 3값·회전 변화 3값·집게 명령 1값이다. 제어 주기는 20 Hz이다. [테이블·홀더 배치](../simulator/xenoarm/envs/pick_place_battery_holder_two_tables.py) · [환경과 제어 인터페이스](../simulator/xenoarm/envs/robosuite_multi.py) |
| 원본 시범 10판 | 시뮬레이터의 홀더 위치·방향으로 집게 경로를 계산한 스크립트 시범이다. 성공 후보 중 배치가 떨어진 시범을 고르고, 독립된 시뮬레이터에서 생성·재생해 들기·놓기 성공을 검증했다. [집기 제어](../demonstrations/collect_source.py) · [후보 선택](../demonstrations/holder_source_set.py) · [독립 생성](../demonstrations/fresh_holder_sources.py) · [실제 사용한 HDF5](../provenance/Panda_Holder_10_MimicGen_Sources.hdf5) |
| MimicGen 증강 | 공식 DataGenerator에 홀더 기준 집어 들기와 도착 테이블 기준 옮겨 놓기의 2단계를 등록했다. 두 단계에 같은 원본을 쓰는 방법과 단계마다 다시 선택하는 방법을 비교한 뒤 혼합했다. 재생에 성공한 시범을 저장했다. [작업 정의](../demonstrations/generate.py) · [방법 선택](pilot.py) · [수집](collect_verified.py) · [동작 재생·기록](../demonstrations/augment_one_verified.py) |
| 시드와 데이터 수 | 증강 방법 비교 시드 61000–61049, 본 수집은 70000부터, 학습 시드 777, 모델 평가 시드 0–49이다. 원본 10판에 증강 200·500·700·1,000판을 각각 더한다. 각 조건은 같은 사전학습 모델에서 독립적으로 시작한다. [목록 구성](milestone_data.py) · [학습 입력 준비](prepare.py) · [평가 초기 배치 50개](results/assessment/poses.json) |

## 학습과 평가 설정

| 항목 | 설정과 근거 |
|---|---|
| HPC | NVIDIA A100-SXM4-40GB 1장. 시뮬레이터는 Python 3.10.12, MuJoCo 3.3.2, robosuite 1.4.0. 학습기는 Python 3.12.16, PyTorch 2.11.0+cu128, LeRobot 0.7.1, PEFT 0.21.2. [HPC 경로와 환경 변수](env.sh) |
| LoRA | rank 32와 64, alpha는 각각 32와 64. Batch 8, 2,000 optimizer steps, AdamW, 학습률 0.0001, BF16. 50스텝 행동을 예측하고 그중 10스텝을 실행한 뒤 다시 관측한다. [rank 32 설정](pi05_10_policy.py) · [rank 64 설정](../comparisons/rank32-vs-rank64/rank64/pi05_10_policy.py) · [증강 200판 rank 32 실제 학습 기록](results/pi05_aug200_rank32/training.json) |
| 평가 | 같은 50개 초기 배치에서 각각 최대 800 제어 스텝. 물체를 잡은 채 시작 높이보다 4cm 이상 3스텝 연속 들어 올린 뒤 환경의 놓기 성공 판정을 만족해야 전체 성공이다. 200판 rank 32의 공식 결과에는 기존 평가기를 썼고, 후속 진단은 같은 성공 기준에 거리·접촉 기록을 추가한다. [기존 평가기](../pi05-original10-eval50/pi05_10_eval.py) · [진단 평가기](eval_pi05_stages.py) · [공식 50회 결과](results/pi05_aug200_rank32/results.json) |

## HPC 실행 명령

아래 명령은 연구실 HPC에 준비된 체크포인트·토크나이저·가상환경·원본 파일 경로를 기준으로 한다. 다른 서버에서는 먼저 [env.sh](env.sh)의 경로와 원본 10판 기준 모델 폴더를 맞춘다. 현재 작업은 이미 실행 중이며, 공유를 위해 같은 작업을 다시 시작할 필요는 없다.

```bash
cd /home/jovyan/projects/xenoarm_molmoact2_5f1efe4/holder_pi05_mimicgen_paired1000_20261203
source ./env.sh
```

**원본 시범을 처음부터 다시 생성할 경우**에는 새 출력 폴더에서 다음 순서로 실행한다. 기존 실험의 입력을 정확히 재사용하려면 위에 링크한 HDF5를 쓴다.

```bash
demo_tools=$(dirname "$(dirname "$HOLDER_SOURCE")")
repro=$(mktemp -d "$PWD/source-repro.XXXXXX")
"$sim" "$demo_tools/holder_source_set.py" collect "$repro"
"$sim" "$demo_tools/fresh_holder_sources.py" "$repro"
"$sim" "$demo_tools/check_holder_replay.py" "$repro/fresh"
"$sim" "$demo_tools/export_holder_source_only.py" "$repro/fresh"
```

**전체 증강·학습·평가**는 준비된 HPC 실험 폴더에서 다음 진입점으로 실행한다.

```bash
bash pipeline.sh
```

이 스크립트가 증강 방법 비교, 검증된 1,000판 수집, 각 데이터 크기별 학습과 평가를 조율한다. 이번 세션에서는 이미 수집이 진행되는 중에 200판을 먼저 학습했고, 중간 규모 비교를 추가했다. 그때 사용한 보조 진입점은 [200판 선행 학습](start_200_rank32_early.sh)과 [중간 규모 실행기](run_milestones.sh)이다. 기존 파이프라인이 1,000판 조건을 맡는 세션에서는 `bash run_milestones.sh --existing-pipeline`을 쓴다.

**증강 200판 rank 32 한 조건**에서 실행기가 호출하는 명령은 아래와 같다. 학습은 조건별 `training.json`이 없을 때 시작한다. 평가기는 정책 서버의 소켓이 열린 뒤 실행한다. 이 순서, 소켓 대기, GPU 잠금, 서버 종료까지 [실행기](run_milestones.sh)에 들어 있다.

```bash
"$sim" prepare.py 200
cd pi05_aug200_rank32
PYTHONPATH="$PWD/deps" "$trainer" pi05_10_policy.py train
PYTHONPATH="$PWD/deps" "$trainer" pi05_10_policy.py serve >server.log 2>&1 &
# 서버 준비 후, 같은 조건 폴더에서 평가
PYTHONPATH="$holder/overlay" "$sim" pi05_10_eval.py
```

`prepare.py`가 실제 조건별 학습 파일을 만들며, 전체 시점 번호를 저장된 이미지 캐시의 행 번호에 연결한다. 200판 rank 32의 HPC 실행 파일이 이 방식으로 생성된 코드와 일치하는지 확인했다. 이 조건의 학습은 2,000스텝, 약 18분 10초였고 전체 과제 성공은 0/50이었다. 진행 중인 다른 조건의 결과는 [팀 W&B](https://forge.coreweave.com/wandb/gist-infonet/xenoarm-proposal/runs/panda-holder-mimicgen-paired-20261203-protocol)에서 확인할 수 있다.
