# Panda 배터리 홀더 π0.5 실험과 HPC 반납 전 기록

기록 시각 2026-12-08 13:11:22 (KST). π0.5에 LoRA rank 32를 적용했다. 학습 시드는 777, 배치는 8이다.
완료된 각 평가는 시드 0~49의 홀더 시작 위치와 방향을 공유한다.

| 시범 방식 | 원본 + 증강 | 학습 스텝 | 집기 | 들기 | 놓기 | 결과 |
|---|---:|---:|---:|---:|---:|---|
| 기존 방식 | 10 + 100 | 10,000 | 6/50 | 4/50 | 1/50 | [검증 JSON](runs/original-matrix/standard/aug100/step10000/verified.json) |
| 기존 방식 | 10 + 100 | 50,000 | 13/50 | 10/50 | 5/50 | [기존 평가 재사용](runs/original-matrix/standard/aug100/step50000/verified.json) |
| 기존 방식 | 10 + 300 | 10,000 | 6/50 | 5/50 | 0/50 | [검증 JSON](runs/original-matrix/standard/aug300/step10000/verified.json) |
| 기존 방식 | 10 + 300 | 50,000 | 6/50 | 3/50 | 0/50 | [검증 JSON](runs/original-matrix/standard/aug300/step50000/verified.json) |
| 기존 방식 | 10 + 500 | 10,000 | 14/50 | 7/50 | 2/50 | [검증 JSON](runs/original-matrix/standard/aug500/step10000/verified.json) · [영상 50개](runs/original-matrix/standard/aug500/step10000/videos) |
| 고쳐 잡기 | 20 + 100 | 2,000 | 6/50 | 2/50 | 0/50 | [검증 JSON](runs/original-matrix/regrasp/aug100/step2000/verified.json) |
| 고쳐 잡기 | 20 + 100 | 4,000 | 5/50 | 4/50 | 1/50 | [검증 JSON](runs/original-matrix/regrasp/aug100/step4000/verified.json) |
| 고쳐 잡기 | 20 + 100 | 8,000 | 6/50 | 1/50 | 0/50 | [검증 JSON](runs/original-matrix/regrasp/aug100/step8000/verified.json) |
| 고쳐 잡기 | 20 + 100 | 30,000 | 13/50 | 7/50 | 2/50 | [검증 JSON](runs/original-matrix/regrasp/aug100/step30000/verified.json) |
| 고쳐 잡기 | 20 + 100 | 50,000 | 14/50 | 10/50 | 1/50 | [검증 JSON](runs/original-matrix/regrasp/aug100/step50000/verified.json) |

기존 방식의 원본 10판 + 증강 500판 모델의 10,000스텝 평가를 13:58 KST에 추가 확인했다. 동일한 50곳에서 집기 14판, 들기 7판, 놓기 2판(4%)에 성공했다.

## 집게 중심 보정

원본 시범 5/10판의 재생 검증 결과를 확보했다. 두 번째 시범은 시작 배치를 맞추고 집게 높이를 6mm 올려 중심 오차를 9.3mm에서 2.30mm로 낮췄다. 4mm 미만 판정과 들어 옮기는 재생 검증을 통과했다.

[로그와 코드](runs/centered-restart/) · [검증된 50판 비교 CSV](eval50.csv) · [팀 W&B](https://wandb.ai/gist-infonet/xenoarm-proposal/runs/ppcybljp)

기록 당시 미완료 상태는 각 작업의 학습 이력, 시범 진행률과 로그에서 확인할 수 있다. 평가 영상 450개는 각 스텝의 `videos` 폴더에서 볼 수 있다. 학습 데이터와 체크포인트는 반납 전 로컬 아카이브에 보존했다.

[증강 100·300·500판 1만 스텝 W&B 비교](https://wandb.ai/gist-infonet/xenoarm-proposal/runs/6pgat7c0)
