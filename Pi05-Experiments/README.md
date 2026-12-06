# π0.5 실험

| 로봇과 과제 | 비교한 내용 | 결과와 실행 기록 |
|---|---|---|
| Panda · 배터리 홀더를 반대 테이블에 놓기 | 원본 10판 + 증강 100판을 고정하고 누적 학습 횟수만 변경 | [2천·4천·8천 결과와 5만 실험](Panda-Battery-Holder-MimicGen-and-Pi05-LoRA/pi05-wide10-aug100-50k-eval50/) |
| Panda · 배터리 홀더 | 기존 시범과 위치·접근 방향을 다양화한 원본 10판 비교 | [같은 50곳 비교](Panda-Battery-Holder-MimicGen-and-Pi05-LoRA/pi05-wide10-vs-original10/) |
| Panda · 배터리 홀더 | 새 원본에서 100판·200판 증강 | [학습 설정 및 평가](Panda-Battery-Holder-MimicGen-and-Pi05-LoRA/pi05-wide10-mimicgen-100-200-eval50/) |
| Panda · 배터리 홀더 | 초기 원본 10판, LoRA rank 32·64, 증강 200·500·700·1,000판 시리즈 | [전체 기록](Panda-Battery-Holder-MimicGen-and-Pi05-LoRA/) · [증강 결과](Panda-Battery-Holder-MimicGen-and-Pi05-LoRA/augmented-200-1000/results/) · [원본 기준선](Panda-Battery-Holder-10-Original-Demos/) |
| UR5e · 블록 들어 올리기 | 스크립트 시범 40판, 기존 격자 40곳과 새 위치 50곳 평가 | [학습과 시연 기록](UR5e-Block-Lift-40-Demos-Eval90/) · [90곳 결과](UR5e-Block-Lift-40-Demos-Eval90/eval_seen40_unseen50_20261122/) |
| Panda · 공개 Pick Place D0 | L4에서 시범을 읽고 모델을 2회 업데이트한 연결 시험 | [실행 설정과 로그](Panda-MimicGen-PickPlace-L4-2-Update-Smoke-Test/) |

[모델별 실험 목차](../README.md)
