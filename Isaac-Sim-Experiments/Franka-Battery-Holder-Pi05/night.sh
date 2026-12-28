# 자는 동안 할 일을 차례대로 하기:  nohup bash night.sh > night.txt 2>&1 &
cd ~/jungwon/battery_isaac || exit 1
source ~/jungwon/miniconda3/bin/activate isaac
export OMNI_KIT_ALLOW_ROOT=1 OMNI_KIT_ACCEPT_EULA=YES
learn=~/jungwon/miniconda3/envs/pi05/bin/python
say() { echo "[$(TZ=Asia/Seoul date '+%m/%d %H:%M')] $1"; }

say "1. 지금 하는 시험이 끝나기를 기다림"
while pgrep -f '[e]val6\.py' > /dev/null; do sleep 20; done
sleep 30                                # GPU가 비워질 시간

say "2. 짧은 확인 (30번만 배워 보기)"
if ! $learn -u train6.py test > test110b.txt 2>&1; then
    say "멈춤: 짧은 확인 실패. test110b.txt를 보기"
    exit 1
fi

say "3. 2판 학습 시작 (24000번, 약 14시간)"
for try in 1 2 3; do                    # 중간에 꺼지면 저장된 곳부터 이어서
    $learn -u train6.py train 24000 >> train110b.txt 2>&1 && ok=1 && break
    say "학습이 꺼짐 ($try번째)"
    sleep 60
done
if [ -z "$ok" ]; then
    say "멈춤: 학습 실패. train110b.txt를 보기"
    exit 1
fi

say "4. 2판 로봇 시험 (50곳)"
python -u eval6.py 2 24000 > eval_2.txt 2>&1
grep '시험 끝' eval_2.txt
say "5. 1판 로봇 나머지 시험 (50곳까지)"
python -u eval6.py 1 12000 > eval_1.txt 2>&1
grep '시험 끝' eval_1.txt
say "모두 끝!"
