# 배터리 홀더 옮기기 · π0.5 LoRA rank 32와 64 비교

같은 원본 시범 10판을 학습한 Panda가 홀더를 더 잘 집어 반대편 테이블에 놓는지 비교한다. rank는 LoRA가 가중치를 조정할 수 있는 방향의 수를 제한하는 설정이다. 각 rank를 학습 시드 777로 한 번씩 평가한다.

### 같은 배치 50개에서 홀더를 어디까지 옮겼나

| π0.5 LoRA | 집기 | 4cm 이상 들기 | 반대 테이블에 놓기 | 학습한 가중치 수 | 학습 시간 | 최대 텐서 메모리 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rank 32 | 5/50 (10%) | 2/50 (4%) | 0/50 (0%) | 2,705,408 | 18분 12초 | 22.51 GiB |
| rank 64 | 6/50 (12%) | 5/50 (10%) | 0/50 (0%) | 5,410,816 | 18분 16초 | 22.55 GiB |

rank 64에서 들어 올린 배치가 3개 늘었다. 두 모델 모두 들어 올린 배치는 1개, rank 32에서만 들린 배치는 1개, rank 64에서만 들린 배치는 4개였다. 두 모델 모두 홀더를 목적지에 놓은 횟수는 0회다. 학습 시드 하나에서 관찰한 차이이므로 여러 번 학습했을 때도 같은 순위일지는 알 수 없다. [배치별 비교 50행](paired-eval50.csv) · [항목별 집계](comparison.json)

각 시드의 홀더 시작 좌표가 두 실행에서 일치하는지 확인했다(허용 오차 0.0000001m). 집기는 시뮬레이터의 그리퍼 파지 판정이 한 번이라도 성립할 때, 들기는 잡은 채로 초기 높이보다 4cm 이상 높은 상태가 3스텝 연속일 때 기록했다. 놓기는 들기 이후 환경의 목적지 성공 판정까지 충족해야 한다. 두 영상은 같은 배치를 시드별로 비교할 수 있다. [rank 32 영상 50개](https://forge.coreweave.com/wandb/gist-infonet/xenoarm-proposal/runs/panda-holder-pi05-original10-s777-2k-v1) · [rank 64 영상 50개](https://forge.coreweave.com/wandb/gist-infonet/xenoarm-proposal/runs/panda-holder-pi05-original10-r64-s777-2k-v1)

### 학습과 평가 조건

| 통제한 조건 | 두 실행에 사용한 설정 |
| --- | --- |
| 원본 모델과 시범 | 사전학습 모델 `lerobot/pi05_base`, 성공 시범 10판(5,603시점), 증강 시범 0판 |
| 입력·행동 | 같은 외부/손목 카메라, 관절·그리퍼 상태, 같은 지시문, 7차원 행동 |
| 학습량 | 시드 777, 배치 8, 2,000번 업데이트, AdamW 학습률 0.0001 |
| LoRA 위치·배율 | 행동 전문가 attention의 Q·V 및 행동·시간 투영층. rank 32는 alpha 32, rank 64는 alpha 64로 두 실행 모두 alpha/r = 1 |
| 시작 가중치 | 각각 같은 기본 가중치에서 새 LoRA를 초기화. 완료된 rank 32 기준선과 독립적으로 학습한 rank 64 한 번을 비교 |
| 평가 | 동일한 초기 배치 50개(시드 0~49), 예측한 10개 행동마다 새로 관찰, 최대 800스텝. 집기·4cm 이상 들기·반대 테이블에 놓기를 각각 기록 |

[rank 32의 학습·평가·영상](../../../Panda-Battery-Holder-10-Original-Demos/) · [rank 32 W&B](https://forge.coreweave.com/wandb/gist-infonet/xenoarm-proposal/runs/panda-holder-pi05-original10-s777-2k-v1) · [rank 64 W&B](https://forge.coreweave.com/wandb/gist-infonet/xenoarm-proposal/runs/panda-holder-pi05-original10-r64-s777-2k-v1)

[pi05_holder_rank64_setup.py](pi05_holder_rank64_setup.py)는 완료된 rank 32 디렉터리에서 학습 입력 배열과 기본 모델을 공유하고 새 실행 폴더를 만든다. rank 32의 학습된 가중치나 optimizer 상태는 복사하지 않는다. [실제 입력 배열 지문과 설정](rank64/comparison_config.json), [rank 64 학습 코드](rank64/pi05_10_policy.py), [시드별 비교 코드](compare_pi05_holder_ranks.py).

```bash
python pi05_holder_rank64_setup.py /path/to/holder_pi05_10demo /path/to/holder_pi05_10demo_rank64
bash /path/to/holder_pi05_10demo_rank64/pi05_10_run.sh
python compare_pi05_holder_ranks.py /path/to/holder_pi05_10demo /path/to/holder_pi05_10demo_rank64 ./comparison
```

실행 스크립트는 기존 HPC의 프로젝트·가상환경 경로를 사용한다.
