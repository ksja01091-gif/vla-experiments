# Panda 배터리 홀더 · 재파지 포함 원본 20판과 MimicGen 100판 증강 코드

Panda가 홀더를 집어 반대 테이블에 놓는 시범을 생성한다. 원본은 서로 다른 배치에서 수집한 스크립트 시범 10판과, 첫 집기를 놓친 뒤 집게를 다시 열고 위치를 고쳐 잡는 시범 10판으로 구성한다.

| 단계 | 코드 | 역할 |
| --- | --- | --- |
| 원본 수집 | [collect20.py](collect20.py), [recovery_motion.py](recovery_motion.py) | 홀더의 위치·방향과 팔 동작을 기록하고 재생을 검사한다. |
| 데이터 증강 | [augment100.py](augment100.py) | 원본마다 5판씩 생성을 시도한다. 학습에 사용할 초기 배치를 평가 50곳과 대조하고, 성공한 행동을 재생해 통과한 판을 저장한다. |
| 학습 입력 검사 | [package_data.py](package_data.py) | 두 카메라의 관측, 행동 길이, 배치 중복을 확인한다. 재파지 시범에서 잘못 닫은 구간을 학습 정답에서 제외한다. |
| 환경과 실행 순서 | [run_all.sh](run_all.sh), [hpc-support](hpc-support), [시뮬레이터](../simulator/) | 당시 실행 순서와 공유 모듈을 보관한다. 셸 파일은 원래 HPC 디렉터리 배치를 사용한다. |

**재실행할 때** MuJoCo·robosuite·MimicGen과 프로젝트의 시뮬레이션 의존성을 준비하고, 이전 실험의 평가 배치 파일 `reference_poses.json`을 이 폴더에 둔다. 검증된 원본 백업 `verified_demo20.tar.gz`를 이 폴더에서 풀면 `dataset/`이 복원된다. 설치된 Python 환경에서 다음 순서로 실행한다.

```bash
export PYTHONPATH="$PWD:$PWD/hpc-support:$PWD/../simulator:${PYTHONPATH:-}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python augment100.py
python package_data.py
python preview.py
```

원본부터 다시 수집하려면 [run_all.sh](run_all.sh)에서 참조하는 이전 10판 데이터와 경로도 복원해야 한다. 증강 완료는 출력 `dataset100.json`, 학습에 사용할 수 있는 판과 구간은 `training_index.json`과 `quality_report.json`에서 확인한다. 이 폴더는 코드 백업이며 시범·모델 가중치는 별도로 보관한다.