# 남은 실험을 모두 알아서 하기:  nohup bash all.sh > all.txt 2>&1 &
# 1. 원본 10개 학습을 지금 멈추기 (500번마다 저장돼 있어서 날아가지 않음)
# 2. 증강 로봇(A)을 12000번 배운 때로 시험 → 40번 넘게 성공하면 앞으로 모두 12000번, 아니면 16000번
# 3. 정한 횟수로 원본 로봇 시험 → A 회복 시험 → C 학습과 시험 → B 학습과 시험
cd ~/jungwon/battery_isaac || exit 1
source ~/jungwon/miniconda3/bin/activate isaac
export OMNI_KIT_ALLOW_ROOT=1 OMNI_KIT_ACCEPT_EULA=YES
say() { echo "[$(TZ=KST-9 date '+%m/%d %H:%M')] $1"; }         # 한국 시간으로 적기
stop() { say "멈춤: $1"; exit 1; }
score() { echo "$(grep -c ',성공,' eval/$1/result.csv 2>/dev/null)"; }          # 보통 시험에서 성공한 수
many() { tail -n +2 eval/$1/result.csv 2>/dev/null | wc -l; }                   # 보통 시험을 본 수
exam() {                                # 보통 시험 50번 (이미 다 했으면 건너뜀)
    [ "$(many $1_$2)" -ge 50 ] || python -u eval.py $1 $2 > log/eval_$1_$2.txt 2>&1
    [ "$(many $1_$2)" -ge 50 ] || stop "$1 $2번 시험이 끝까지 안 됨. log/eval_$1_$2.txt를 보기"
    say "[점수] $1 로봇, $2번 배움: $(score $1_$2)/50 성공"
}
mkdir -p log; exec 9> log/all.lock
flock -n 9 || stop "all.sh가 이미 켜져 있음"

pkill -f '^bash auto\.sh' && say "전에 예약한 auto.sh는 끔"
if [ ! -d models/ten ]; then
    [ -e pi05b_10/memo_12000.pt ] || stop "원본 10개 학습이 아직 12000번이 안 됨. 조금 뒤에 다시 하기"
    say "1. 원본 10개 학습 멈추기"
    pkill -f '^bash night3\.sh'         # 이것을 먼저 꺼야 학습을 다시 켜지 않음
    pkill -f '^\S*python\S*( -u)? (train6|eval6)\.py'
    for i in $(seq 40); do              # 완전히 꺼질 때까지 기다리기
        pgrep -f '^\S*python\S*( -u)? (train6|eval6)\.py' > /dev/null || break
        sleep 3
    done
    say "멈춤 (배운 것은 저장돼 있음). 폴더 정리"
    bash tidy.sh > log/tidy.txt 2>&1
    [ -e models/ten/memo_12000.pt ] && [ -e models/A/memo_12000.pt ] || stop "정리가 안 됨. log/tidy.txt를 보기"
fi

say "2. 증강 로봇(A)을 12000번 배운 때로 시험"
exam A 12000
if [ "$(score A_12000)" -ge 40 ]; then export STEP=12000; else export STEP=16000; fi
say "앞으로 모든 로봇은 $STEP번으로 비교 (A의 전 점수: 16000번 44/50, 24000번 42/50)"

if [ ! -e models/ten/memo_$STEP.pt ]; then
    say "원본 10개 로봇을 $STEP번까지 마저 배우기"
    ~/jungwon/miniconda3/envs/pi05/bin/python -u train.py ten $STEP >> log/train_ten.txt 2>&1 || stop "log/train_ten.txt를 보기"
fi
say "3. 원본 10개 로봇 시험"
exam ten $STEP

say "4. 회복 시험 맛보기 (A, 10번)"
python -u recover.py A $STEP 2 > log/taste.txt 2>&1
grep '점수' log/taste.txt
note=recover/A_$STEP/result.csv         # 실수가 없는 판을 하나도 못 하거나, 뺀 판이 많으면 시험이 이상한 것
if grep -q '회복 시험 끝' log/taste.txt && grep -q '^none,.*,성공,' $note && [ "$(grep -c ',뺌,' $note)" -le 3 ]; then
    say "맛보기 괜찮음. A → C → B 순서로 시작"
    bash run.sh A C B
else
    say "맛보기가 이상해서 A 회복 시험은 미루고, C → B를 먼저 함. log/taste.txt를 보기"
    bash run.sh C B
fi
