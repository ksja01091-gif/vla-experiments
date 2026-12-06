# MimicGen Stack D0 재생·로봇 간 시범 생성

Panda로 큐브 하나를 들어 다른 큐브 위에 올리는 공개 시범 `demo_0` 한 판을 사용했습니다. **Panda에서는 행동값을 공통 형식으로 바꿨다가 되돌려도 같은 시점에 성공했습니다. UR5e에서는 Panda 명령을 그대로 재생하면 0/5, UR5e에 맞춰 움직임을 다시 생성하면 5/5였습니다.**

## 1. Panda 행동값을 바꿔도 같은 동작이 나왔나?

| 시작 상태 | Panda 원본 명령 | 공통 형식으로 변환 후 복원한 명령 |
| --- | ---: | ---: |
| 시범에 저장된 시작 상태 1곳 | 1/1 · 101번째 동작에서 성공 | 1/1 · 101번째 동작에서 성공 |
| 큐브 배치를 바꾼 시작 상태 6곳 | 0/6 | 0/6 |

두 명령열 모두 102개 행동을 실행했습니다. 변환 과정은 XenoArm의 위치·회전 스케일과 그리퍼 값 변환을 적용한 뒤 OSC 제어기 입력으로 복원하는 방식입니다. Colab에서 원본과 복원된 행동값의 최대 차이는 약 `5.26e-08`이었습니다. 새 배치에서도 명령열은 고정이어서 큐브 위치에 맞춰 움직임이 조정되지 않았습니다. [Colab 재현 노트북](Panda_MimicGen_Stack_D0_Replay.ipynb) · [HPC의 시범별 재생 기록](panda_replay.json)

## 2. 다른 로봇에 맞춰 다시 생성하면 쌓을 수 있나?

| 대상 로봇 | MimicGen 시범 생성 성공 | 저장된 시범을 별도로 다시 실행 |
| --- | ---: | --- |
| UR5e | **5/5** | 같은 시작 상태에서 Panda 원본 0/5, UR5e용 시범 **5/5** |
| KUKA LBR iiwa | **5/5** | — |
| Kinova Gen3 | **4/5** | — |

각 로봇에 Robotiq 2F-85 그리퍼를 사용했습니다. 공식 MimicGen 코드는 **새 배치에서 큐브의 시뮬레이터 위치를 읽고**, Panda 시범의 팔 끝 경로를 그 위치에 맞춰 조정합니다. UR5e에서는 저장된 초기 상태 5곳을 각각 복원해 두 명령열을 비교했습니다. Panda 원본 명령은 5판 모두 집기에 실패했고, UR5e용 명령은 5판 모두 집고 쌓았습니다. [로봇별 시도 기록](retarget_generation.json) · [UR5e 시범별 재생 기록](ur5e_replay.json)

이 결과의 범위는 Stack D0 한 과제의 행동값 변환과 시범 생성입니다. CPU에서 시뮬레이터로 측정했습니다. pp4 데이터 변환 전체와 MolmoAct 모델의 학습·추론 성능은 별도 검증이 필요합니다.

## 재현 방법

원본은 MimicGen의 [`core/stack_d0.hdf5`](https://huggingface.co/datasets/amandlek/mimicgen_datasets/blob/main/core/stack_d0.hdf5)입니다. Panda의 원래 시작 상태는 위 Colab 노트북에서 검증할 수 있습니다.

로봇별 생성은 Python 3.11, robosuite 1.4.1, MuJoCo 2.3.7 환경에서 진행했습니다. 설치한 [공식 MimicGen 저장소](https://github.com/NVlabs/mimicgen/tree/c0fbff22ba40060f05a917a80817f3f5c20731e7)의 경로를 `MIMICGEN`, 원본 HDF5 경로를 `SOURCE`에 지정하고 이 디렉터리에서 실행합니다.

```bash
python prepare_retarget.py "$SOURCE" "$MIMICGEN" stack_run
python "$MIMICGEN/mimicgen/scripts/prepare_src_dataset.py" \
    --dataset stack_run/panda_demo0_source.hdf5 --env_interface MG_Stack --env_interface_type robosuite
for robot in ur5e iiwa kinova3; do
    python "$MIMICGEN/mimicgen/scripts/generate_dataset.py" --config "stack_run/${robot}.json"
done
python replay_ur5e.py "$SOURCE" stack_run/panda_demo0_to_ur5e/demo.hdf5
```

각 시범 생성은 시드 7로 5회 시도했습니다. 추가 행동 노이즈는 0이고 카메라를 사용하지 않았습니다.
