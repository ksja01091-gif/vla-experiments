# eval6.py가 알아서 켜는 파일 (pi05 방): 사진을 받으면 π0.5의 명령을 돌려줌
import json
import os
import sys
import numpy as np
out = os.fdopen(os.dup(1), 'wb')        # 답은 여기로만 보내고
os.dup2(2, 1)                           # 다른 글자는 think6.txt에 적기
MODEL, STEP = sys.argv[1], sys.argv[2]
sys.argv = sys.argv[:1]
import torch
if MODEL == '1':                        # 1판과 2판은 배운 곳이 달라서 따로 부르기
    from train5 import PHOTOS, Robot, base
else:
    from train6 import PHOTOS, Robot, base

folder = f'{base}/' + {'1': 'pi05_110', '2': 'pi05b_110', '10': 'pi05b_10'}[MODEL]
setting = json.load(open(f'{folder}/setting.json'))
assert setting['photos'] == PHOTOS
robot = Robot(setting['limits'], setting['task'])
robot.load_memo(torch.load(f'{folder}/memo_{STEP}.pt', map_location='cpu', weights_only=True))
out.write(b'ready')
out.flush()
photo, size = 224 * 224 * 3, 3 * 224 * 224 * 3 + 9 * 4 + 8
while True:
    data = sys.stdin.buffer.read(size)
    if len(data) < size:                # 시험이 끝나면 같이 끝내기
        break
    photos = {name: np.frombuffer(data, 'u1', photo, k * photo).reshape(1, 224, 224, 3).copy()
        for k, name in enumerate(('cam4', 'hand', 'cam1'))}
    state = np.frombuffer(data, 'f4', 9, 3 * photo).reshape(1, 9).copy()
    torch.manual_seed(int(np.frombuffer(data, 'i8', 1, 3 * photo + 36)[0]))
    out.write(robot.act(photos, state)[0, :10].astype('f4').tobytes())
    out.flush()
