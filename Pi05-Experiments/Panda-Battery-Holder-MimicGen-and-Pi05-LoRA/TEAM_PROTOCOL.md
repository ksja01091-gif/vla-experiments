# 팀 XenoArm 실험 기준과 배터리 홀더 기준선 비교

팀 `main`의 설정 리비전은 `062cd28a635bb391f80cd038d70602b562f13c7e`이다. 아래 팀 열은 저장소에서 정한 실험 설계이고, 오른쪽 열은 실제 실행 기록이다.

| 항목 | 팀 main 기준 | 이번 Panda 배터리 홀더 실험 |
| --- | --- | --- |
| 학습 시드 | 정식 비교 777, 911, 2022. LoRA rank 탐색은 777 하나 | 777 하나로 rank 32 기준선 한 번 학습 |
| 평가 배치 | 모든 모델에 시드 0~49, 총 50개 고정 | 0~49 고정. 같은 배치에서 기존 BC-RNN 결과와 비교 |
| 학습 시범 | 5·10·20판을 비교하며 대표 조건은 10판 | 자체 스크립트 성공 시범 10판. 증강 시범은 기준선에 0판 포함 |
| 과제 | 기본 캔 옮기기, 선택 과제는 네 물체를 각각 지정된 칸에 놓는 pp4 | 가운데 Panda가 홀더 1개를 반대편 평평한 테이블에 놓기 |
| π0.5 초기 가중치 | OpenPI `pi05_libero_pytorch` | LeRobot `lerobot/pi05_base` |
| LoRA 대상 | 언어·시각 모델과 행동 전문가의 attention 및 FFN을 설정에 명시 | 행동 전문가 attention의 Q·V와 행동·시간 투영층. 학습 파라미터 2,705,408개 |
| LoRA rank | 본 실험 32 | 32 (alpha 32) |
| 학습량 | 3,000 업데이트, 배치 32, 학습률 0.00005, warmup 200 | 2,000 업데이트, 배치 8, 고정 학습률 0.0001 |
| 행동 재예측 및 평가 길이 | pp4 설정에서 5스텝마다 재예측, 최대 1,000스텝 | 10스텝마다 재예측, 최대 800스텝 |
| 영상 | pp4 설정에서 원본 256, 모델 입력 224 | 원본 외부·손목 RGB 각각 128×128, 모델 입력 224×224 |

훈련 시드는 데이터 추출 순서 등 학습 중 난수를 정한다. 평가 시드는 물체가 어디서 출발하는지 정한다. 정식 비교에서 학습 시드 3개를 사용하면 **서로 다르게 학습한 모델 3개가 같은 50개 배치를 한 번씩** 푼다. 조건 하나당 총 150회 평가하지만 초기 배치의 종류는 50개다. 이번 결과는 777 한 번의 관측값이다.

증강 효과를 비교할 때는 이 기준선과 초기 모델, LoRA 적용 위치, 업데이트 수, 학습 시드, 평가 배치를 맞춘다. 팀 표준과 수치 비교가 필요하면 표에 표시된 차이를 함께 보고한다.

팀 원문은 [시드·시범 기준](https://github.com/infonet-gist/XenoArm/blob/062cd28a635bb391f80cd038d70602b562f13c7e/configs/pipeline.yaml#L30-L34), [교사 LoRA 학습 설정](https://github.com/infonet-gist/XenoArm/blob/062cd28a635bb391f80cd038d70602b562f13c7e/configs/pipeline.yaml#L57-L65), [교사 학습 절차](https://github.com/infonet-gist/XenoArm/blob/062cd28a635bb391f80cd038d70602b562f13c7e/docs/wp1-teacher.md), [pp4 평가 설정](https://github.com/infonet-gist/XenoArm/blob/062cd28a635bb391f80cd038d70602b562f13c7e/configs/robosuite_pickplace4_openpi_eval.json)에 있다. 이번 실행은 [학습 기록](pi05-original10-eval50/training.json)에서 확인한다.
