# 홀더가 손안에서 얼마나 기울었는지 재기 (읽기만 함, 아무것도 고치지 않음)
import glob
import os
import numpy as np

base = os.path.dirname(os.path.abspath(__file__))

def turned(a, b):                       # 두 방향이 몇 도 다른가
    return np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))

def measure(file):
    data = np.load(file)
    hand, holder, command = data['hand'], data['holder'], data['command']
    held = np.where(command[:, 7] < 0.02)[0][15:]   # 꽉 잡고 있는 순간들
    # 손에서 본 홀더의 방향 (손이 움직여도, 꽉 잡았으면 변하지 않아야 함)
    seen = [hand[k][:3, :3].T @ holder[k][:3, :3] for k in held]
    tilt = max(turned(seen[0], s) for s in seen)
    final = np.degrees(np.arccos(np.clip(holder[-1][2, 2], -1, 1)))
    return tilt, final

for name in ('augmented', 'augmented3', 'augmented4'):
    files = sorted(glob.glob(f'{base}/{name}/*.npz'))
    if not files:
        print(f'\n[{name}] 파일 없음')
        continue
    result = [(*measure(f), os.path.basename(f)[:-4]) for f in files]
    tilt = np.array([r[0] for r in result])
    print(f'\n[{name}] {len(files)}개  기울기 가운데값 {np.median(tilt):.1f}도'
        f'  가장 큼 {tilt.max():.1f}도')
    print('  10도 미만 {}개 / 10~20도 {}개 / 20~30도 {}개 / 30도 이상 {}개'.format(
        (tilt < 10).sum(), ((tilt >= 10) & (tilt < 20)).sum(),
        ((tilt >= 20) & (tilt < 30)).sum(), (tilt >= 30).sum()))
    print(f'  다 놓은 뒤 기울기, 가장 큰 것 {max(r[1] for r in result):.1f}도')
    if name == 'augmented4':
        print('  많이 기운 순서:')
        order = sorted(result, reverse=True)
        for i in range(0, len(order), 5):
            print('   ' + '  '.join(f'{r[2]} {r[0]:.0f}도' for r in order[i:i + 5]))
print('\n끝!')
