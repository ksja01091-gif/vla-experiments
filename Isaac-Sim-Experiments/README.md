# Isaac Sim 실험

이 폴더는 **Isaac Sim**에서 한 실험만 모은 곳입니다. `Pi05-Experiments`, `ACT-Experiments` 등 다른 폴더의 배터리 홀더·Panda 실험은 **MuJoCo**에서 했습니다. 시뮬레이터, 시범, 평가 방법이 서로 다르므로 두 쪽의 성공률을 바로 비교하지 않습니다.

| 실험 | 로봇 | 모델 | 결과 (시뮬레이션) |
|---|---|---|---|
| [배터리 홀더 옮기기](Franka-Battery-Holder-Pi05/) | Franka Panda | π0.5 + LoRA | 복구 시범 48개를 넣자 못 잡은 상태에서 0/40 → 15/40 성공 (일반 시험 43/50) |
