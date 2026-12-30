# 시범을 π0.5가 읽는 모양으로 바꾸기 (원래 시범 파일은 읽기만 함)
# 쓰는 법:  python convert.py B      (110개 + 보통 증강 48개 → data/B)
#           python convert.py C      (110개 + 고치는 시범 48개 → data/C)
import json
import os
import sys
from glob import glob
from multiprocessing import Pool
import numpy as np
from PIL import Image

# ===== 0. 내가 정한 것 =====
CAMERAS = {'cam4': 'CAM4', 'cam1': 'CAM1', 'hand': 'HAND'}   # 집는 쪽, 놓는 쪽, 손목
TASK = 'Pick up the battery holder and place it on the opposite table.'
SIZE = 224                              # π0.5가 받는 사진 크기 (픽셀)

base = os.path.dirname(os.path.abspath(__file__))
EXTRA = {'B': 'augmented_more/aug_*.npz', 'C': 'fix_demo/fix_*.npz'}       # 로봇마다 더 넣을 시범
if len(sys.argv) != 2 or sys.argv[1] not in EXTRA:
    sys.exit('python convert.py B  또는  python convert.py C')
NAME = sys.argv[1]
source, out = f'{base}/augmented', f'{base}/data/{NAME}'

def length(path):                       # 시범 하나가 몇 장면인지
    return len(np.load(path)['command'])

def fill(job):                          # 시범 하나를 자기 자리(first~)에 옮겨 적기
    path, first = job
    d = np.load(path)
    n = len(d['command'])
    for new, old in CAMERAS.items():
        photos = d[old]
        assert len(photos) == n, f'{path} {old} 사진 수가 다름'
        page = np.load(f'{out}/{new}.npy', mmap_mode='r+')
        for i, photo in enumerate(photos):
            page[first + i] = Image.fromarray(photo).resize((SIZE, SIZE))
        page.flush()
    state, action = d['joints'].astype('f4'), d['command'].astype('f4')
    assert state.shape == (n, 9) and action.shape == (n, 8), path
    assert np.isfinite(state).all() and np.isfinite(action).all(), path
    return state, action

if __name__ == '__main__':
    if os.path.exists(f'{out}/info.json'):                   # 맨 끝에 만드는 파일이라, 있으면 다 된 것
        sys.exit(0)
    os.makedirs(out, exist_ok=True)
    demos = sorted(glob(f'{source}/demo*.npz'))
    augs = sorted(glob(f'{source}/aug_*.npz'))
    more = sorted(glob(f'{base}/{EXTRA[NAME]}'))
    print(f'로봇 {NAME}: 원본 {len(demos)}개 + 증강 {len(augs)}개 + 추가 {len(more)}개', flush=True)
    assert (len(demos), len(augs), len(more)) == (10, 100, 48), '시범 수가 맞지 않음'
    files = demos + augs + more                              # 앞의 110개는 A와 같은 순서
    with Pool(4) as pool:
        sizes = pool.map(length, files, chunksize=1)
        starts = np.cumsum([0] + sizes)                      # 시범마다 시작하는 줄
        total = int(starts[-1])
        print(f'모두 {total}장면, 사진을 옮기는 중', flush=True)
        for new in CAMERAS:                                  # 빈 사진첩 만들기
            np.lib.format.open_memmap(f'{out}/{new}.npy', mode='w+',
                dtype='u1', shape=(total, SIZE, SIZE, 3)).flush()
        rows = []
        jobs = zip(files, starts[:-1].tolist())
        for k, row in enumerate(pool.imap(fill, jobs), 1):
            rows.append(row)
            if k % 10 == 0:
                print(f'{k}/{len(files)}', flush=True)
    state = np.concatenate([r[0] for r in rows])             # 지금 자세
    action = np.concatenate([r[1] for r in rows])            # 다음 명령
    end = np.repeat(starts[1:] - 1, sizes)                   # 그 시범의 마지막 줄
    np.save(f'{out}/state.npy', state)
    np.save(f'{out}/action.npy', action)
    np.save(f'{out}/end.npy', end)

    # 잘 옮겨졌는지: 시범 5개를 골라 원래 파일과 다시 비교하기
    for k in np.linspace(0, len(files) - 1, 5).astype(int):
        d, i = np.load(files[k]), sizes[k] // 2
        for new, old in CAMERAS.items():
            want = np.asarray(Image.fromarray(d[old][i]).resize((SIZE, SIZE)))
            got = np.load(f'{out}/{new}.npy', mmap_mode='r')[starts[k] + i]
            assert np.array_equal(want, got), f'{files[k]} 사진이 다름'
        assert np.array_equal(action[starts[k] + i], d['command'][i].astype('f4'))
        assert end[starts[k] + i] == starts[k + 1] - 1
    json.dump(dict(task=TASK, cameras=CAMERAS, demos=len(demos), frames=total,
        demo_frames=int(starts[len(demos)]), starts=starts.tolist(),
        names=[os.path.basename(f)[:-4] for f in files]),
        open(f'{out}/info.json', 'w'), indent=1)
    print('자세', state.shape, ' 명령', action.shape)
    print('변환 끝! 원래 파일과 비교해서 똑같음')
