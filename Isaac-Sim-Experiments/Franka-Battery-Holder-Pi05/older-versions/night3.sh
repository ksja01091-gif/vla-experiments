# 원본 10개로만 배우고 시험 보기 (증강 효과 비교용):  nohup bash night3.sh > night3.txt 2>&1 &
cd ~/jungwon/battery_isaac || exit 1
source ~/jungwon/miniconda3/bin/activate isaac
export OMNI_KIT_ALLOW_ROOT=1 OMNI_KIT_ACCEPT_EULA=YES
learn=~/jungwon/miniconda3/envs/pi05/bin/python
say() { echo "[$(TZ=KST-9 date '+%m/%d %H:%M')] $1"; }         # 한국 시간으로 적기

if pgrep -f '^\S*python\S*( -u)? (train6|eval6|fail6|fix_demo)\.py' > /dev/null; then
    say "멈춤: 아직 다른 실험이 도는 중"
    exit 1
fi
say "1. 짧은 확인 (30번만 배워 보기)"
if ! $learn -u train6.py test 10 > test10b.txt 2>&1; then
    say "멈춤: 짧은 확인 실패. test10b.txt를 보기"
    exit 1
fi
say "2. 원본 10개로 학습 시작 (24000번, 약 14시간)"
ok=
for try in 1 2 3; do                    # 중간에 꺼지면 저장된 곳부터 이어서
    $learn -u train6.py train 24000 10 >> train10b.txt 2>&1 && ok=1 && break
    say "학습이 꺼짐 ($try번째)"
    sleep 60
done
if [ -z "$ok" ]; then
    say "멈춤: 학습 실패. train10b.txt를 보기"
    exit 1
fi
for step in 24000 16000; do             # 2판과 똑같은 두 지점에서 시험
    say "3. 시험 (${step}번 배운 것, 50곳)"
    python -u eval6.py 10 $step > eval_10_$step.txt 2>&1
    grep '시험 끝' eval_10_$step.txt
done
say "모두 끝!"
