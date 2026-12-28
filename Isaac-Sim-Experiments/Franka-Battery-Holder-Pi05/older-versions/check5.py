# 5판 110개를 전부 한눈에 보는 사진 만들기 (읽기만 함, 시범 파일은 안 바뀜)
import os
from glob import glob
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw

SIZE = 180                              # 작은 사진 한 장의 크기 (픽셀)
COLS = 11                               # 한 줄에 몇 장
folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'augmented5')

def angle(a, b):                        # 두 방향이 몇 도 다른지
    return np.degrees(np.arccos(np.clip(a @ b, -1, 1)))

def look(path):                         # 시범 하나에서 사진 2장 뽑기
    name = os.path.basename(path)[:-4]
    d = np.load(path)
    hand, holder = d['hand'][:, :3, :3], d['holder'][:, :3, :3]
    held = np.where(d['command'][:, 7] < 0.02)[0]       # 쥐고 있는 순간들
    seen = [hand[k].T @ holder[k] for k in held]
    turn = [np.degrees(np.arccos(np.clip((np.trace(seen[0].T @ s) - 1) / 2,
        -1, 1))) for s in seen]
    worst = int(np.argmax(turn))                        # 가장 많이 돌아간 순간
    lean = angle(holder[0][:, 2], holder[-1][:, 2])     # 끝났을 때 기운 정도
    return (name, turn[worst], lean, small(d['HAND'][held[worst]],
        f'{name} : {turn[worst]:.0f}'), small(d['CAM1'][-1], f'{name} : {lean:.0f}'))

def small(photo, text):
    img = Image.fromarray(photo).resize((SIZE, SIZE))
    ImageDraw.Draw(img).text((5, 4), text, fill=(255, 0, 0))
    return img

def sheet(photos, name):                # 작은 사진들을 큰 종이 한 장에 붙이기
    rows = -(-len(photos) // COLS)
    paper = Image.new('RGB', (COLS * SIZE, rows * SIZE), 'white')
    for i, img in enumerate(photos):
        paper.paste(img, (i % COLS * SIZE, i // COLS * SIZE))
    paper.save(f'{folder}/{name}', quality=90)

if __name__ == '__main__':
    files = sorted(glob(f'{folder}/*.npz'))
    print(f'시범 {len(files)}개를 읽는 중', flush=True)
    with Pool(4) as pool:               # 4개씩 나눠서 읽기
        found = pool.map(look, files, chunksize=1)
    sheet([f[3] for f in found], 'check_carry.jpg')
    sheet([f[4] for f in found], 'check_end.jpg')
    print('옮길 때 5도 넘게 돌아간 것:',
        [f'{f[0]} {f[1]:.0f}도' for f in found if f[1] > 5])
    print('놓은 뒤 5도 넘게 기운 것:',
        [f'{f[0]} {f[2]:.0f}도' for f in found if f[2] > 5])
    print('확인 사진 완성!')
