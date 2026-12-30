# 원본 10개 학습(night3.sh)이 다 끝난 뒤 한 번만: 이름에서 숫자를 빼고, 끝난 것은 '옛날것'으로 옮기기 (지우지 않음)
# 쓰는 법:  bash tidy.sh
cd ~/jungwon/battery_isaac || exit 1
if pgrep -f '^(\S*python\S*( -u)? \S*(train|eval|think|recover|augment|fix_demo)[0-9]?\.py|bash (night3|run)\.sh)'; then
    echo "아직 학습이나 시험이 도는 중이라 정리하지 않음"
    exit 1
fi
old=옛날것/1229
mkdir -p "$old" data models eval log
move() {                                # 있는 것만, 같은 이름이 없을 때만 옮기기
    [ -e "$1" ] || return
    if [ -e "$2" ]; then echo "같은 이름이 있어서 그대로 둠: $1"; else mv -nv "$1" "$2"; fi
}
# 1. 쉬운 이름으로 바꾸기
move augmented5 augmented               # 원본 10개 + 증강 100개
move pi05_data data/A                   # 학습용으로 바꾼 것
move pi05b_110 models/A                 # 로봇 A (전의 2판)
move pi05b_10 models/ten                # 원본 10개로만 배운 로봇
move eval6/2_24000 eval/A_24000
move eval6/2_16000 eval/A_16000
move eval6/10_24000 eval/ten_24000
move eval6/10_16000 eval/ten_16000
# 2. 다 쓴 것은 옛날것으로
for f in augment5.py train6.py eval6.py think6.py night3.sh night3.txt test10b.txt train10b.txt \
    eval_10_24000.txt eval_10_16000.txt think6.txt recover.txt recover_think.txt eval6 auto.sh auto.txt; do
    move "$f" "$old/$f"
done
echo; echo "정리 끝! 지금 남은 것:"; ls -pN
