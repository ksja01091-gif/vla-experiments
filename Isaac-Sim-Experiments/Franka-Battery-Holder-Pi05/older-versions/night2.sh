# night.sh가 다 끝난 뒤에 이어서 할 일:  nohup bash night2.sh > night2.txt 2>&1 &
cd ~/jungwon/battery_isaac || exit 1
source ~/jungwon/miniconda3/bin/activate isaac
export OMNI_KIT_ALLOW_ROOT=1 OMNI_KIT_ACCEPT_EULA=YES
say() { echo "[$(TZ=KST-9 date '+%m/%d %H:%M')] $1"; }         # 한국 시간으로 적기
busy() { pgrep -f '^(\S*python\S*( -u)? (train6|eval6)\.py|bash night\.sh)' > /dev/null; }

if ! busy; then
    say "멈춤: 지금 도는 학습을 못 찾음. 이 글을 Claude에게 보내기"
    exit 1
fi
say "1. night.sh가 끝나기를 기다림"
free=0
while [ $free -lt 3 ]; do               # 3분 동안 계속 비어 있어야 시작
    sleep 60
    if busy; then free=0; else free=$((free + 1)); fi
done

say "2. 실수를 고치는 시범 3개만 먼저"
python -u fix_demo.py 3 > fix_3.txt 2>&1
ok=$(grep -c ',OK,' fix_demo/list.csv 2> /dev/null)
if [ "${ok:-0}" -ge 3 ]; then
    say "3. 3개 성공, 48개까지 만들기"
    python -u fix_demo.py 48 > fix_48.txt 2>&1
    tail -n 1 fix_48.txt
else
    say "3. 건너뜀: 3개를 못 만듦. fix_3.txt를 보기"
fi

say "4. 16000번 배운 2판 로봇 시험 (50곳)"
python -u eval6.py 2 16000 > eval_2_16000.txt 2>&1
grep '시험 끝' eval_2_16000.txt
say "모두 끝!"
