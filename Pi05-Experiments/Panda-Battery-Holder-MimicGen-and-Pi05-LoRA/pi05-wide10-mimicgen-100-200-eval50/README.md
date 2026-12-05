# Panda 배터리 홀더 · 새 시범 10판에서 MimicGen으로 100판과 200판 증강

홀더의 시작 위치와 접근 방향을 다양하게 만든 [원본 시범 10판](../pi05-wide10-vs-original10/)에서 출발한다. 두 모델이 같은 50곳에서 홀더를 잡고, 들고, 반대편 테이블에 내려놓는지 비교한다.

| 항목 | 100판 증강 | 200판 증강 |
|---|---|---|
| 실제 학습 시범 | 원본 10 + 생성 100 = 110판 | 원본 10 + 생성 200 = 210판 |
| 데이터 구성 | 8개 시작 위치·방향 구간에 12~13판씩 | 앞의 100판을 포함해 구간마다 25판씩 |
| 학습 조건 | π0.5 기본 가중치에서 시작, 행동 전문가 Q·V LoRA rank 32, 시드 777, 배치 8, 2,000회 업데이트 | 동일 |
| 평가 | MuJoCo에서 시드 0~49의 고정 초기 배치 50개 | 동일 |
| 팀 W&B | [100판 실행](https://forge.coreweave.com/wandb/gist-infonet/xenoarm-proposal/runs/panda-holder-wide10-mimicgen-pi05-20261205-aug100-r32) | [200판 실행](https://forge.coreweave.com/wandb/gist-infonet/xenoarm-proposal/runs/panda-holder-wide10-mimicgen-pi05-20261205-aug200-r32) |

생성한 행동을 해당 초기 상태에서 다시 재생해 들기와 놓기를 검증한다. 그중 중복이 없고 평가 때와 초기 위치·방향이 정확히 겹치지 않는 성공 시범을 구성에 넣는다. 학습은 시범당 같은 가중치를 주는 대신 전체 프레임에서 시점을 무작위로 뽑는다. 두 조건 모두 16,000개 시점을 중복 허용으로 추출한다.

`setup_collection.sh`와 `collect_nested.py`가 수집을 진행하고, `train_and_evaluate.sh`가 데이터 묶음별로 학습과 평가를 실행한다. `compare.py`는 평가 50판의 초기 배치와 실제 성공 수를 확인한다. 기존 [홀더 증강 실험](../augmented-200-1000/)의 생성·학습·평가 코드를 재사용한다.

[평가 결과표 및 100개 영상](RESULTS.md)
