# 배운 장면을 다시 보여주고, π0.5의 답이 정답과 몇 cm 다른지 재기 (시뮬 없이 몇 분)
# 쓰는 법:  python seen5.py 110 12000      (시범 110개로, 12000번 배운 로봇)
import json
import sys
import numpy as np
if len(sys.argv) != 3:
    sys.exit('python seen5.py 110 12000')
DEMOS, STEP = int(sys.argv[1]), int(sys.argv[2])

# ===== 0. 내가 정한 숫자 =====
AHEAD = {'멀리서 (잡기 2.2초 전)': 45, '바로 위 (잡기 1초 전)': 20}   # 몇 개 뒤 명령을 볼까
GOOD = 1.0                       # 이만큼(cm)보다 가까우면 정확하다고 보기

# ===== 1. 관절 각도 7개 → 손끝이 있는 곳 (Franka 설계 숫자) =====
LINKS = [(0, .333, 0), (0, 0, -1), (0, .316, 1), (.0825, 0, 1),
    (-.0825, .384, -1), (0, 0, 1), (.088, 0, 1)]
def hand_box(q):
    box = np.tile(np.eye(4), (len(q), 1, 1))
    for k, (a, d, up) in enumerate(LINKS):
        c, s = np.cos(q[:, k]), np.sin(q[:, k])
        ca, sa = (1, 0) if up == 0 else (0, up)
        m = np.zeros((len(q), 4, 4))
        m[:, 0, 0], m[:, 0, 1], m[:, 0, 3] = c, -s, a
        m[:, 1, 0], m[:, 1, 1], m[:, 1, 2], m[:, 1, 3] = s * ca, c * ca, -sa, -d * sa
        m[:, 2, 0], m[:, 2, 1], m[:, 2, 2], m[:, 2, 3] = s * sa, c * sa, ca, d * ca
        m[:, 3, 3] = 1
        box = box @ m
    box[:, :3, 3] += 0.2104 * box[:, :3, 2]     # 팔 끝에서 손가락 끝까지
    turn = -np.pi / 4                           # 손은 팔 끝에 45도 돌아가 붙어 있음
    along = np.cos(turn) * box[:, :3, 0] + np.sin(turn) * box[:, :3, 1]
    return box[:, :3, 3], along                 # 손끝 위치, 홀더의 긴 방향

def moments(action, starts):            # 시범마다: 손이 홀더 위에 막 도착하는 순간
    found = []
    for a, b in zip(starts, np.r_[starts[1:], len(action)]):
        grab = a + np.where(action[a:b, 7] < 0.02)[0][0]       # 집게를 닫는 순간
        spot = hand_box(action[a:grab + 1, :7].astype(float))[0][:, :2]
        near = np.linalg.norm(spot - spot[-1], axis=1) < 0.003
        found.append(a + len(near) - np.argmin(near[::-1]))    # 그때부터는 계속 3mm 안
    return np.array(found)

# ===== 2. 시범마다 물어보고 정답과 비교하기 (가장 중요!) =====
def main():
    import torch
    from train5 import PHOTOS, Robot, base, book
    folder = f'{base}/pi05_{DEMOS}'
    setting = json.load(open(f'{folder}/setting.json'))
    info = json.load(open(f'{book}/info.json'))
    photo = {k: np.load(f'{book}/{k}.npy', mmap_mode='r') for k in PHOTOS}
    state, action = np.load(f'{book}/state.npy'), np.load(f'{book}/action.npy')
    starts = info['starts']
    if DEMOS == 10:                             # 원본 10개만 배웠으면 그것만 보기
        starts = starts[:11]
    robot = Robot(setting['limits'], setting['task'])
    robot.load_memo(torch.load(f'{folder}/memo_{STEP}.pt', map_location='cpu', weights_only=True))
    torch.manual_seed(777)
    grab = np.array([a + np.where(action[a:b, 7] < 0.02)[0][0]
        for a, b in zip(starts[:-1], starts[1:])])      # 시범마다 집게를 닫는 순간
    print(f'시범 {len(grab)}개로 확인 시작 ({STEP}번 배운 로봇)', flush=True)
    goal, begin = moments(action[:starts[-1]], np.array(starts[:-1])), np.array(starts[:-1])
    tests = {'도착 1초 전 (아직 가는 중)': (np.maximum(goal - 19, begin), goal)}
    for name, ahead in AHEAD.items():
        assert (grab - ahead >= begin).all()
        tests[name] = (grab - ahead, grab)
    for name, (first, last) in tests.items():
        answers = []
        for k in range(0, len(grab), 4):
            i, j = first[k:k + 4], last[k:k + 4]
            plan = robot.act({c: photo[c][i] for c in PHOTOS}, state[i])
            answers.append(plan[np.arange(len(i)), j - i])
        guess, _ = hand_box(np.concatenate(answers)[:, :7].astype(float))
        right, along = hand_box(action[last, :7].astype(float))
        gap = (guess - right) * 100
        flat = np.linalg.norm(gap[:, :2], axis=1)       # 위에서 봤을 때 빗나간 거리
        slide = np.abs((gap * along).sum(1))            # 그중 홀더의 긴 방향
        print(f'\n[{name}]')
        print(f'  빗나간 거리: 보통 {np.median(flat):.1f} cm, 가장 큰 것 {flat.max():.1f} cm')
        print(f'  홀더의 긴 방향으로만: 보통 {np.median(slide):.1f} cm, 가장 큰 것 {slide.max():.1f} cm')
        print(f'  {GOOD:.0f} cm 안에 맞힌 시범: {(flat < GOOD).sum()}/{len(flat)}', flush=True)
    print('\n확인 끝!')

if __name__ == '__main__':
    main()
