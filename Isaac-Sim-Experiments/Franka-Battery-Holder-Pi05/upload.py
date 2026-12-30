# 시범과 배운 머리를 허깅페이스에 '비공개'로 올리기 (원래 파일은 읽기만 함)
# 쓰는 법:  python upload.py        (다시 하면 이미 올린 것은 건너뜀)
import os
import re
import shutil
from getpass import getpass
from glob import glob
import torch
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError
from safetensors.torch import save_file

# ===== 0. 내가 정한 것 =====
STEP = 16000
HEADS = {'ten': 'demos-10', 'A': 'demos-110',       # 서버 이름 → 올릴 이름 (시험이 끝난 머리만 적기)
    'C': 'demos-158-recovery', 'B': 'demos-158-augmented'}
DEMOS = [('augmented', 'demo*.npz', 'original', 10),    # 서버 폴더, 파일, 올릴 폴더, 있어야 할 개수
    ('augmented', 'aug_*.npz', 'augmented', 100),
    ('fix_demo', 'fix_*.npz', 'recovery', 48),
    ('augmented_more', 'aug_*.npz', 'augmented_more', 48)]
MODEL_REPO, DATA_REPO = 'battery-holder-pi05-lora', 'battery-holder-demos'
base = os.path.dirname(os.path.abspath(__file__))
box = f'{base}/upload_box'              # 올릴 모델을 잠깐 담아 두는 곳 (끝나면 지움)

MODEL_CARD = '''---
license: gemma
base_model: lerobot/pi05_base
tags: [robotics, vision-language-action, lora, isaac-sim]
---
# 배터리 홀더 옮기기: π0.5 LoRA

Isaac Sim 속 Franka 로봇팔이 배터리 홀더를 집어 반대편 테이블에 놓도록 π0.5를 LoRA(r=32)로 학습한 것입니다.
**시뮬레이션 결과이며, 실제 로봇에서는 시험하지 않았습니다.** 연구 중인 자료라 내용이 바뀔 수 있습니다.

| 폴더 | 학습한 시범 | 일반 시험 | 못 잡은 채 이동 중 | 못 잡은 채 반대편 도착 | 옆으로 빗나감 | 가운데가 아닌 곳을 잡음 |
|---|---|---:|---:|---:|---:|---:|
| `demos-10` | 원본 10 | 19/50 | - | - | - | - |
| `demos-110` | 원본 10 + 증강 100 | 44/50 | 0/20 | 0/20 | 5/20 | 19/20 |
| `demos-158-recovery` | 위 110 + 복구 시범 48 | 43/50 | 13/20 | 2/20 | 11/20 | 16/20 |
| `demos-158-augmented` | 위 110 + 일반 증강 48 | 44/50 | 0/20 | 0/20 | 6/20 | 19/20 |

모두 16,000 step 학습했습니다. 일반 시험은 처음부터 하는 시험이고, 나머지는 일부러 실수시킨 상태에서 시작하는 복구 시험입니다. `-`는 이 표를 쓸 때 아직 시험하지 않은 것입니다.

- 각 모델은 한 번씩만 학습했습니다. 빗나감과 가운데가 아닌 곳을 잡음의 차이는 우연일 수 있습니다.
- **알려진 문제:** 빗나간 채 내려갈 때 시뮬레이터에서 손가락이 홀더의 얇은 벽을 뚫는 일이 있어, "옆으로 빗나감"은 다시 시험할 예정입니다.
- 들어 있는 것은 새로 배운 LoRA 부분뿐입니다. `lerobot/pi05_base`와 `train.py`의 `Robot`이 있어야 쓸 수 있습니다.
- 입력: 카메라 3대, 관절 9개, 작업 문장. 출력: 앞으로 20개(1초)의 관절 명령.

Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms.
'''
DATA_CARD = '''---
tags: [robotics, imitation-learning, isaac-sim]
---
# 배터리 홀더 옮기기 시범 206개

Isaac Sim 속 Franka 로봇팔이 배터리 홀더를 집어 반대편 테이블에 놓는 시범입니다. **모두 시뮬레이션이고 코드가 만든 시범입니다.**

| 폴더 | 개수 | 내용 |
|---|---:|---|
| `original` | 10 | 원본 시범 |
| `augmented` | 100 | 원본의 잡는 동작을 새 위치와 각도로 옮긴 것 (MimicGen 방식을 참고해 직접 만듦) |
| `recovery` | 48 | 일부러 실수시킨 뒤 고치는 동작 (`above` 옆으로 빗나감, `wrong` 엉뚱한 곳을 잡음, `empty` 빈손으로 떠남) |
| `augmented_more` | 48 | `recovery`와 비교하려고 `augmented`와 같은 방법으로 더 만든 것 |

`recovery`에는 실수하는 부분은 없고 고치는 부분부터 들어 있습니다.

파일 하나(`npz`)가 시범 하나이고, 1초에 20번 기록했습니다.
`CAM1`~`CAM4`와 `HAND`(카메라), `joints`(관절 9개), `command`(팔 7개 + 집게), `hand`와 `holder`(위치와 방향)가 들어 있습니다.
'''

# ===== 1. 올릴 것이 다 있는지 먼저 보기 =====
for folder, name, _, count in DEMOS:
    found = len(glob(f'{base}/{folder}/{name}'))
    assert found == count, f'{folder}/{name}: {count}개여야 하는데 {found}개'
for head in HEADS:
    assert os.path.exists(f'{base}/models/{head}/memo_{STEP}.pt'), f'{head} 머리가 없음'

# ===== 2. 로그인 (토큰은 화면에도 안 보이고, 서버에 저장하지도 않음) =====
while True:
    token = getpass('허깅페이스 토큰을 붙여 넣고 Enter (안 보이는 게 정상): ')
    found = re.findall('hf_[A-Za-z0-9]+', token)     # 섞여 들어온 이상한 글자는 빼고 토큰만 찾기
    print(f'{len(token)}글자가 들어옴')
    if len(found) != 1 or token.count('hf_') != 1:
        print('  → 토큰이 아니거나 두 번 붙여 넣음. hf_로 시작하는 글자를 복사해서 한 번만 붙여 넣기')
        continue
    api = HfApi(token=found[0])
    try:
        info = api.whoami()
        break
    except HfHubHTTPError as e:
        if e.response is None or e.response.status_code != 401:
            raise
        print('  → 허깅페이스가 모르는 토큰이라고 함. 새로 만들어서 다시 붙여 넣기')
groups = [g['name'] for g in info['orgs']]
print('내 이름:', info['name'], '  내 조직:', ', '.join(groups) or '없음')
me = input('올릴 곳의 이름 (선배와 같이 보려면 조직 이름): ').strip()
assert me in [info['name'], *groups], '위에 나온 이름 중 하나를 똑같이 적기'
model_repo, data_repo = f'{me}/{MODEL_REPO}', f'{me}/{DATA_REPO}'
for repo, kind in ((model_repo, 'model'), (data_repo, 'dataset')):
    api.create_repo(repo, repo_type=kind, private=True, exist_ok=True)
    assert api.repo_info(repo, repo_type=kind).private, f'{repo}가 비공개가 아니라서 멈춤'
print(f'{me}에 비공개로 올리기 시작', flush=True)

# ===== 3. 배운 머리 올리기 =====
shutil.rmtree(box, ignore_errors=True)
for head, name in HEADS.items():
    os.makedirs(f'{box}/{name}')
    memo = torch.load(f'{base}/models/{head}/memo_{STEP}.pt', map_location='cpu', weights_only=True)
    save_file({k: v.contiguous().clone() for k, v in memo.items()}, f'{box}/{name}/lora_{STEP}.safetensors')
    shutil.copy(f'{base}/models/{head}/setting.json', f'{box}/{name}/setting.json')
    for test in ('eval', 'recover'):    # 점수표도 같이 (있는 것만)
        score = f'{base}/{test}/{head}_{STEP}/result.csv'
        full = {'eval': 50, 'recover': 100}[test]
        if os.path.exists(score) and len(open(score).readlines()) > full:     # 끝까지 본 시험만
            shutil.copy(score, f'{box}/{name}/{test}.csv')
shutil.copy(f'{base}/train.py', f'{box}/train.py')
open(f'{box}/README.md', 'w').write(MODEL_CARD)
api.upload_folder(repo_id=model_repo, folder_path=box, commit_message='배운 머리 올리기')
shutil.rmtree(box)
print('배운 머리 올림', flush=True)

# ===== 4. 시범 올리기 (이미 다 올라간 폴더는 건너뜀) =====
there = api.list_repo_files(data_repo, repo_type='dataset')
api.upload_file(repo_id=data_repo, repo_type='dataset', path_in_repo='README.md',
    path_or_fileobj=DATA_CARD.encode())
for folder, name, to, count in DEMOS:
    if sum(f.startswith(to + '/') for f in there) == count:
        print(f'{to} {count}개는 이미 있음')
        continue
    print(f'{to} {count}개 올리는 중', flush=True)
    api.upload_folder(repo_id=data_repo, repo_type='dataset', folder_path=f'{base}/{folder}',
        path_in_repo=to, allow_patterns=name, commit_message=f'{to} {count}개')

# ===== 5. 다 올라갔는지 세어 보기 =====
there = api.list_repo_files(data_repo, repo_type='dataset')
for _, _, to, count in DEMOS:
    found = sum(f.startswith(to + '/') for f in there)
    print(f'{to}: {found}/{count}')
    assert found == count
print(f'끝! 비공개라서 로그인해야 보임\nhttps://huggingface.co/{model_repo}\nhttps://huggingface.co/datasets/{data_repo}')
