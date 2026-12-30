# VLA 로봇 학습 실험

## Isaac Sim 실험

MuJoCo 실험과 섞이지 않도록 [Isaac-Sim-Experiments](Isaac-Sim-Experiments/) 폴더에 따로 모았습니다.

| 모델 | 로봇과 실험 | 결과 (시뮬레이션) |
|---|---|---|
| π0.5 | [Franka 배터리 홀더 옮기기](Isaac-Sim-Experiments/Franka-Battery-Holder-Pi05/) | 복구 시범 48개를 넣자 못 잡은 상태에서 0/40 → 15/40 성공 (일반 시험 43/50) |

## 박정원 실험 목차 (Isaac Sim 이전)

| 모델 | 로봇과 실험 | 바로 보기 |
|---|---|---|
| π0.5 | Panda 배터리 홀더 집기·들기·놓기, UR5e 블록 들기, Panda L4 연결 시험 | [π0.5 전체](Pi05-Experiments/) · [홀더 5만 스텝 실험](Pi05-Experiments/Panda-Battery-Holder-MimicGen-and-Pi05-LoRA/pi05-wide10-aug100-50k-eval50/) |
| MolmoAct 7B | Panda·UR5e 기본 모델과 LoRA 모델의 움직임 비교 | [코드와 카메라 영상](MolmoAct-Experiments/molmoact-7b-d-0812-panda-ur5e/) |
| MolmoAct2 | Panda·UR5e 데이터 변환, Panda 네 물체 옮기기, 캔 시범 수 비교 | [실험 목록](MolmoAct-Experiments/README.md) · [캔 100·200·400판 결과](MolmoAct-Experiments/molmoact2-panda-can-scripted-100-200-400/RESULTS.md) |
| ACT | Panda 네 물체 집어서 놓기, 집게 위치 보정 비교 | [결과표](ACT-Experiments/Panda-PickPlace-400-Demos/RESULTS.md) |
| BC-RNN | 원본 시범 10판으로 배터리 홀더 옮기기 | [기준 모델 결과](BC-RNN-Experiments/Panda-Battery-Holder-10-Original-Demos/results.json) |
| OpenVLA-7B | LIBERO 그릇 옮기기와 경량화 실험 | [코드·로그·체크포인트 보관 목록](OpenVLA-Experiments/) |
| 시범 재생 | 로봇이 바뀌었을 때 큐브 쌓기 시범 변환 검증 | [로봇별 실험](%EB%A1%9C%EB%B4%87%EB%B3%84%20%EC%8B%9C%EB%B2%94%20%EB%B3%80%ED%99%98%20%EA%B2%80%EC%A6%9D/) |

[UR5e 시범 생성 코드](Pi05-Experiments/UR5e-Block-Lift-40-Demos-Eval90/demonstrations/) · [학습 전 데이터 준비 과정](Pi05-Experiments/UR5e-Block-Lift-40-Demos-Eval90/DATA_PREPARATION_KO.md)
