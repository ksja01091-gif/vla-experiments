# 두 로봇이 실패한 자리를 차례로 다시 보기:  nohup bash fail.sh > fail.txt 2>&1 &
cd ~/jungwon/battery_isaac || exit 1
source ~/jungwon/miniconda3/bin/activate isaac
export OMNI_KIT_ALLOW_ROOT=1 OMNI_KIT_ACCEPT_EULA=YES
for step in 24000 16000; do
    python -u fail6.py $step > fail_$step.txt 2>&1
    grep -E '번 자리|실패한|멈춤:|Error|끝!' fail_$step.txt
done
echo "모두 끝!"
