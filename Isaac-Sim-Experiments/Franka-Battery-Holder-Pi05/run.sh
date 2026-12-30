# 로봇을 차례로 준비 → 학습 → 시험:  STEP=12000 bash run.sh A C B      (보통은 all.sh가 알아서 켜 줌)
# A는 이미 배웠으니 회복 시험만, C와 B는 처음부터 끝까지. 꺼지면 같은 명령을 다시 하면 하던 곳부터 이어서 함
cd ~/jungwon/battery_isaac || exit 1
source ~/jungwon/miniconda3/bin/activate isaac
export OMNI_KIT_ALLOW_ROOT=1 OMNI_KIT_ACCEPT_EULA=YES
learn=~/jungwon/miniconda3/envs/pi05/bin/python
STEP=${STEP:-12000}                      # 모든 로봇을 이만큼 배운 것으로 똑같이 비교
say() { echo "[$(TZ=KST-9 date '+%m/%d %H:%M')] $1"; }         # 한국 시간으로 적기
stop() { say "멈춤: $1"; exit 1; }

[ $# -gt 0 ] || stop "bash run.sh A C B 처럼 로봇 이름을 적기"
for robot in "$@"; do
    case $robot in A|B|C) ;; *) stop "모르는 로봇: $robot" ;; esac
done
pgrep -f '^(\S*python\S*( -u)? (train6?|eval6?|recover|augment|fix_demo)\.py|bash night3\.sh)' > /dev/null && stop "아직 다른 실험이 도는 중"
[ -d models/A ] || stop "먼저 bash tidy.sh 하기"
mkdir -p log

for robot in "$@"; do
    if [ $robot != A ] && [ ! -e models/$robot/memo_$STEP.pt ]; then
        if [ $robot = B ]; then
            say "B: 보통 증강 48개 만들기"
            python -u augment.py >> log/augment.txt 2>&1
        fi
        free=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
        [ -e data/$robot/info.json ] || [ "$free" -ge 40 ] || stop "남은 자리가 ${free}GB뿐임 (40GB 필요)"
        say "$robot: 교과서 만들기"
        $learn -u convert.py $robot >> log/convert_$robot.txt 2>&1 || stop "log/convert_$robot.txt를 보기"
        say "$robot: 짧은 확인"
        $learn -u train.py $robot test > log/test_$robot.txt 2>&1 || stop "log/test_$robot.txt를 보기"
        say "$robot: 학습 시작 ($STEP번, 약 $((STEP * 7 / 12000))시간)"
        for try in 1 2 3; do            # 중간에 꺼지면 저장된 곳부터 이어서
            $learn -u train.py $robot $STEP >> log/train_$robot.txt 2>&1 && break
            say "학습이 꺼짐 ($try번째)"
            sleep 60
        done
        [ -e models/$robot/memo_$STEP.pt ] || stop "학습 실패. log/train_$robot.txt를 보기"
    fi
    if [ $robot != A ]; then
        say "$robot: 보통 시험 50번"
        python -u eval.py $robot $STEP > log/eval_$robot.txt 2>&1
        grep '시험 끝' log/eval_$robot.txt || say "보통 시험이 끝까지 안 됨. log/eval_$robot.txt를 보기"
    fi
    say "$robot: 회복 시험 100번 (자리 20곳 × 5가지)"
    python -u recover.py $robot $STEP 20 > log/recover_$robot.txt 2>&1
    grep '점수' log/recover_$robot.txt || say "회복 시험이 끝까지 안 됨. log/recover_$robot.txt를 보기"
done
say "모두 끝!"
