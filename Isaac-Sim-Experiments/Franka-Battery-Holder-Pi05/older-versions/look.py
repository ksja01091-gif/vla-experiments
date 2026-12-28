# 증강한 npz를 전부 열어서, 눈으로 볼 수 있는 그림과 영상으로 만들기
# (읽기만 하고, 원본과 증강 데이터는 바꾸지 않음)
import glob, os, shutil
from math import atan2, cos, sin
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw

base = os.path.expanduser('~/jungwon/battery_isaac')
out = f'{base}/look'
SIZE, FRAMES = 120, 40                  # 한 칸의 크기, 영상의 장면 수

def small(photo, text, size=SIZE):
    img = Image.fromarray(photo).resize((size, size))
    ImageDraw.Draw(img).text((4, 2), text, fill=(255, 0, 0))
    return np.asarray(img)

def grid(cells, wide=10):               # 작은 사진들을 바둑판으로 붙이기
    cells = cells + [np.zeros_like(cells[0])] * (-len(cells) % wide)
    return np.concatenate([np.concatenate(cells[i:i + wide], axis=1)
        for i in range(0, len(cells), wide)])

def grasp(data):                        # 집는 순간, 홀더 기준으로 손이 어디 있나 (mm)
    k = np.where(data['command'][:, 7] < 0.02)[0][0]
    hand, old = data['hand'][k], data['holder'][k]
    turn = atan2(old[1, 0], old[0, 0])
    dx, dy = hand[:2, 3] - old[:2, 3]
    return 1000 * np.array([cos(turn) * dx + sin(turn) * dy,
        -sin(turn) * dx + cos(turn) * dy])

def open_one(file):
    data = np.load(file)
    name, source = os.path.basename(file)[4:7], int(data['source'])
    cam4, cam1 = data['CAM4'], data['CAM1']
    n = len(cam4)
    # 앞 절반은 집는 테이블(CAM4), 뒤 절반은 내려놓는 테이블(CAM1)
    clip = [small((cam4 if i < n * 0.55 else cam1)[i], name)
        for i in np.linspace(0, n - 1, FRAMES).astype(int)]
    counts = {len(data[k]) for k in ('CAM1', 'CAM2', 'CAM3', 'CAM4', 'HAND',
        'joints', 'hand', 'holder', 'command', 'hand_goal')}
    miss = np.linalg.norm(grasp(data)
        - grasp(np.load(f'{base}/demos/demo_{source:02d}.npz')))
    end = data['holder'][-1][:3, 3]
    placed = (abs(end[0] - 0.24) < 0.226 and abs(end[1] + 0.354) < 0.147
        and abs(end[2] - 0.828) < 0.01)
    return (clip, small(cam4[0], name, 200), small(cam1[-1], name, 200),
        name, source, n, len(counts) == 1, miss, placed)

def compare(number):                    # 원본(왼쪽)과 증강(오른쪽) 나란히
    new = np.load(f'{base}/augmented/aug_{number:03d}.npz')
    source = int(new['source'])
    old = np.load(f'{base}/demos/demo_{source:02d}.npz')
    sides = []
    for data, text in ((old, f'demo {source}'), (new, f'aug {number}')):
        cams = [data[c] for c in ('CAM4', 'HAND', 'CAM1')]
        sides.append([np.concatenate([small(c[i], text, 256) for c in cams])
            for i in np.linspace(0, len(cams[0]) - 1, 70).astype(int)])
    save_gif([np.concatenate(p, axis=1) for p in zip(*sides)],
        f'compare_{number:03d}.gif')

def save_gif(frames, name):
    frames = [Image.fromarray(f) for f in frames]
    frames[0].save(f'{out}/{name}', save_all=True, loop=0,
        append_images=frames[1:], duration=150)

if __name__ == '__main__':
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(f'{base}/augmented/aug_*.npz'))
    print(f'증강 파일 {len(files)}개를 여는 중...', flush=True)
    done = []
    with Pool(4) as pool:
        for one in pool.imap(open_one, files):
            done.append(one)
            if len(done) % 10 == 0:
                print(f'  {len(done)}개 봄', flush=True)
    Image.fromarray(grid([d[1] for d in done])).save(f'{out}/all_start.png')
    Image.fromarray(grid([d[2] for d in done])).save(f'{out}/all_end.png')
    save_gif([grid([d[0][i] for d in done]) for i in range(FRAMES)], 'all.gif')
    compare(4)
    shutil.copy(f'{base}/augmented/aug_004.npz', out)
    with open(f'{out}/check.csv', 'w') as f:
        f.write('aug,source,moments,same_length,grasp_diff_mm,placed\n')
        for d in done:
            f.write(f'{d[3]},{d[4]},{d[5]},{d[6]},{d[7]:.1f},{d[8]}\n')
    print(f'길이가 맞는 파일: {sum(d[6] for d in done)}/{len(done)}')
    print(f'반대 테이블에 놓인 것: {sum(d[8] for d in done)}/{len(done)}')
    print(f'원본과 집는 자리 차이: 가장 큰 것 {max(d[7] for d in done):.1f} mm')
    print('끝!')
