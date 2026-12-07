# Panda 배터리 홀더 옮기기 · MimicGen 시범 증강과 π0.5 LoRA 비교

[재파지 포함 원본 20판과 MimicGen 증강 코드](panda-holder-20-source-regrasp-mimicgen-100/) · [8천 스텝 운반 실패 3판 분석 코드](pi05-wide10-aug100-50k-eval50/step8000-three-grasp-drops/)

[현재 학습량 비교 · 2천·4천·8천·5만 스텝](pi05-wide10-aug100-50k-eval50/) · [π0.5 전체 실험](../README.md)

Panda가 테이블 위의 배터리 홀더 하나를 집어 반대편 테이블에 내려놓는 과제다. 알고 싶은 것은 **같은 원본 시범 10판으로 시작했을 때 MimicGen 시범을 추가하면 π0.5가 처음 보는 배치에서 더 잘 옮기는가**이다.

### 동일한 배치 50개에서 확인한 결과

새로 모은 10판만 학습한 rank 32 모델은 같은 50곳에서 집기 1/50, 들기 1/50, 놓기 0/50이었다. [기존 10판과 같은 위치에서 비교한 표와 영상](pi05-wide10-vs-original10/)

| 정책 | 집기 | 4cm 이상 들기 | 반대 테이블에 놓기 |
| --- | ---: | ---: | ---: |
| BC-RNN | 0/50 | 0/50 | 0/50 (0%) |
| π0.5 LoRA rank 32 | 5/50 | 2/50 | 0/50 (0%) |
| π0.5 LoRA rank 64 | 6/50 | 5/50 | 0/50 (0%) |

같은 원본 10판과 학습 시드 777에서 A100 학습 시간은 rank 32가 18분 12초, rank 64가 18분 16초였다. 두 모델 모두 최종 놓기에는 성공하지 못했다. [rank 32·64 결과, 영상 및 시드별 비교](comparisons/rank32-vs-rank64/) · [rank 32 시드별 판정](pi05-original10-eval50/eval50.csv)

| 단계 | 실행한 내용 | 바로 보기 |
| --- | --- | --- |
| 1. 원본 시범 수집 | MuJoCo에서 제어 스크립트가 18판을 시도해 14판에 성공했다. 서로 다른 위치의 성공 시범 10판을 선정했다. 이 10판의 행동을 각각 초기화한 환경에서 다시 실행했을 때 10판 모두 옮기기에 성공했다. | [10판의 위치와 길이](provenance/episodes.csv) · [재생 검증](provenance/independent_replay.json) |
| 2. MimicGen 증강 시험 | 홀더를 들어 올리는 구간은 홀더 기준, 옮겨 내려놓는 구간은 목표 테이블 기준으로 경로를 바꿨다. 시드 52000에서 새 시범 1판(598스텝)을 생성했고 재생으로 성공을 확인했다. | [증강 코드](demonstrations/generate.py) · [어떤 원본을 썼는지와 재생 결과](provenance/verified.json) |
| 3. π0.5 기준선 | 원본 10판의 5,603개 시점만 사용했다. 시점 8개를 뽑아 각 시점부터 이어지는 최대 50개 행동을 목표로 삼고, LoRA 가중치를 2,000회 업데이트했다. 평가에서는 외부·손목 사진과 로봇 상태로 다음 행동을 예측한다. | [모델 설정·훈련·추론](pi05-original10-eval50/pi05_10_policy.py) · [평가 결과와 영상](pi05-original10-eval50/) |
| 4. 증강 효과 비교 | 다음 비교에서는 같은 원본 10판에 성공을 검증한 증강 시범을 추가한다. 두 모델을 동일한 50개 배치에서 평가하고 집기·들기·최종 놓기를 각각 비교한다. 이 조건의 정책 성공률은 아직 미측정이다. | [팀 기준과 이 실험의 차이](TEAM_PROTOCOL.md) |

**시범 성공률과 모델 성공률**을 따로 읽는다. 재생 10/10은 이미 알고 있는 시범 명령을 같은 장면에 다시 입력한 결과다. π0.5 평가는 사진과 로봇 상태에서 모델이 직접 명령을 만들어야 한다. 원본 10판은 스크립트가 생성했고 사람 원격조종 데이터는 0판이다.

### 코드와 자료 찾기

- [MuJoCo 환경](simulator/xenoarm/envs/pick_place_battery_holder_two_tables.py)에서 테이블·Panda·카메라·홀더 배치를 정한다. [홀더 모양과 물성](simulator/xenoarm/envs/pick_place_battery_holder.py)도 함께 제공한다.
- [원본 수집](demonstrations/collect_source.py) → [성공 시범 선택](demonstrations/holder_source_set.py) → [초기화 후 카메라와 행동 기록](demonstrations/fresh_holder_sources.py) → [독립 재생](demonstrations/check_holder_replay.py) 순서로 읽는다. [수동 조작 도구](demonstrations/manual_record.py)는 별도로 사용할 수 있다.
- [검증된 MimicGen 입력 HDF5](provenance/Panda_Holder_10_MimicGen_Sources.hdf5)에는 궤적과 소작업 표지가 있다. [증강된 예시 HDF5](provenance/Panda_Holder_MimicGen_seed52000.h5)에는 RGB 영상 프레임과 행동이 시간순으로 들어 있다. 원본 학습용 RGB 전체는 수집 단계의 `fresh/dataset/rgb`에 저장되며 각 프레임은 해당 행동을 실행하기 직전 장면이다.
- 정책 실험의 [팀 W&B 기록](https://forge.coreweave.com/wandb/gist-infonet/xenoarm-proposal/runs/panda-holder-pi05-original10-s777-2k-v1)과 [같은 배치의 BC-RNN 기준선](../../BC-RNN-Experiments/Panda-Battery-Holder-10-Original-Demos/)을 대조할 수 있다.

### 증강 1판 재현

robosuite·MuJoCo 및 [실험에 사용한 MimicGen 리비전](https://github.com/NVlabs/mimicgen/tree/c0fbff22ba40060f05a917a80817f3f5c20731e7)을 설치한 Linux 환경에서, 이 문서가 있는 폴더를 작업 경로로 사용한다. `simulator`에는 이번 과제를 실행하는 데 사용한 XenoArm 모듈이 들어 있다.

```bash
export PYTHONPATH="$PWD/simulator:${PYTHONPATH:-}"
export MUJOCO_GL=egl
mkdir -p replay-pilot
python demonstrations/augment_one_verified.py \
    provenance/Panda_Holder_10_MimicGen_Sources.hdf5 replay-pilot --seed 52000 --max-attempts 1
```

결과는 `replay-pilot/verified.json`에 기록된다. 성공한 시범의 손목·외부 카메라 RGB, 로봇 상태와 행동은 같은 폴더의 HDF5를 열어 확인한다.
