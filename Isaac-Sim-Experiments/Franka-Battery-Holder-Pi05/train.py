# π0.5에게 배터리 홀더 옮기기 가르치기: B와 C는 시범만 다르고 나머지 조건은 A와 모두 같음 (3090용)
# 짧게 시험:  python train.py C test
# 진짜 학습:  python train.py C 12000      (12000번까지. 나중에 24000을 넣으면 이어서 더 배움)
import json
import os
import sys
import time
import numpy as np
import sentencepiece
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

# ===== 0. 내가 정하는 숫자 =====
NAME = ''                               # 어느 로봇을 가르칠까 (B, C, ten. 맨 아래에서 정함)
BATCH = 8                               # 한 번에 몇 장면 볼까 (메모리와 관련)
COLLECT = 1                             # 몇 번 모아서 한 번 고칠까 (8 x 1 = 8장면)
RATE = 5e-5                             # 한 번에 얼마나 크게 고칠까 (끝으로 갈수록 1/10까지 줄임)
CHUNK = 20                              # 앞으로 몇 개의 명령을 맞힐까 (1판은 50, 이번엔 20개 = 1초)
SEED = 777
TOTAL = 24000                           # 고치는 크기를 줄여 가는 계획의 끝 (A와 같게, 중간에 멈춰도 그대로)
CROP, LIGHT = 0.05, 0.2                 # 사진을 조금씩 바꿔 보여주기: 최대 5% 자르기, 밝기 20%
# 새로 배울 곳: 사진과 말을 이해하는 쪽(language_model) + 움직이는 쪽(gemma_expert) 모두
WHERE = (r'.*\.(language_model|gemma_expert\.model)\.layers\.\d+\.'
    r'(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)'
    r'|model\.(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out)')

base = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.expanduser('~/jungwon/pi05/base')
book = out = ''                         # 교과서(data/C)와 배운 것을 저장할 곳(models/C)
PHOTOS = {'cam4': 'observation.images.base_0_rgb',          # 집는 쪽
    'hand': 'observation.images.left_wrist_0_rgb',          # 손목
    'cam1': 'observation.images.right_wrist_0_rgb'}         # 놓는 쪽

# ===== 1. 교과서 펴기 =====
class Book:
    def __init__(self):
        self.info = json.load(open(f'{book}/info.json'))
        n = self.info['demo_frames'] if NAME == 'ten' else self.info['frames']
        self.n = n                      # ten은 맨 앞의 원본 10개만
        self.photo = {k: np.load(f'{book}/{k}.npy', mmap_mode='r') for k in PHOTOS}
        self.state = np.load(f'{book}/state.npy')[:n]
        self.action = np.load(f'{book}/action.npy')[:n]
        self.end = np.load(f'{book}/end.npy')[:n]

    def answer(self, i):                # 정답: 앞으로 20개의 명령
        later = np.minimum(i[:, None] + np.arange(CHUNK), self.end[i, None])
        move = self.action[later].copy()
        move[:, :, :7] -= self.state[i, None, :7]   # 팔은 "지금보다 얼마나 더" 움직일지
        return move

    def limits(self):                   # 숫자를 -1~1로 바꿀 때 쓸 작은 값, 큰 값
        moves = self.answer(np.arange(self.n)).reshape(-1, 8)
        both = {'state': self.state, 'action': moves}
        return {k: np.quantile(v, [0.01, 0.99], axis=0).tolist() for k, v in both.items()}

# ===== 2. 모델 준비 =====
class Robot:
    def __init__(self, limits, task):
        self.task = task
        self.limits = {k: np.array(v, dtype='f4') for k, v in limits.items()}
        self.words = sentencepiece.SentencePieceProcessor(
            model_file=f'{model_dir}/paligemma_tokenizer.model')
        sees = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224))
            for k in PHOTOS.values()}
        sees['observation.state'] = PolicyFeature(type=FeatureType.STATE, shape=(9,))
        does = {'action': PolicyFeature(type=FeatureType.ACTION, shape=(8,))}
        policy = PI05Policy(PI05Config(input_features=sees, output_features=does,
            dtype=torch.bfloat16, device='cuda', freeze_vision_encoder=True,
            train_expert_only=False, gradient_checkpointing=True,    # 메모리 아끼기
            chunk_size=CHUNK, n_action_steps=10))
        weights = policy._convert_openpi_state_dict(load_file(f'{model_dir}/model.safetensors'))
        policy.load_state_dict(weights, strict=True)    # 하나라도 안 맞으면 멈춤
        del weights
        # LoRA: 큰 모델은 그대로 두고, 작은 메모지만 새로 배우기
        self.net = get_peft_model(policy, LoraConfig(r=32, lora_alpha=32,
            target_modules=WHERE, lora_dropout=0.0))
        self.memo = {k: v for k, v in self.net.named_parameters() if v.requires_grad}
        # 빠르게: 안 배우는 눈(사진 읽는 부분)은 가볍게 계산하고, 같은 계산을 두 번 덜 하기
        policy.model.paligemma_with_expert._vision_autocast = lambda image: True
        policy.model.gradient_checkpointing_enabled = False

    def scale(self, x, key):            # 숫자를 -1~1로 바꾸기
        low, high = self.limits[key]
        return (2 * (x - low) / np.maximum(high - low, 1e-6) - 1).astype('f4')

    def look(self, photos, state):      # 사진 + 자세 + 말을 모델이 읽는 모양으로
        state = np.clip(self.scale(state, 'state'), -1, 1)
        level = np.digitize(state, np.linspace(-1, 1, 257)[:-1]) - 1
        text = [f"Task: {self.task}, State: {' '.join(map(str, row))};\nAction: "
            for row in level]
        ids = self.words.encode(text, add_bos=True)
        longest = max(map(len, ids))
        assert longest <= 200
        token = torch.zeros((len(ids), longest), dtype=torch.long)
        mask = torch.zeros((len(ids), longest), dtype=torch.bool)
        for k, line in enumerate(ids):
            token[k, :len(line)], mask[k, :len(line)] = torch.tensor(line), True
        batch = {OBS_LANGUAGE_TOKENS: token.cuda(), OBS_LANGUAGE_ATTENTION_MASK: mask.cuda()}
        for k, name in PHOTOS.items():
            batch[name] = torch.from_numpy(photos[k]).cuda().permute(0, 3, 1, 2).float() / 255
        return batch

    def load_memo(self, memo):
        assert memo.keys() == self.memo.keys()
        with torch.no_grad():
            for k, p in self.memo.items():
                p.copy_(memo[k])

    @torch.no_grad()
    def act(self, photos, state):       # 배운 뒤: 앞으로 20개의 명령 내놓기
        self.net.eval()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            move = self.net.get_base_model().predict_action_chunk(self.look(photos, state))
        low, high = self.limits['action']
        move = (move.float().cpu().numpy() + 1) / 2 * np.maximum(high - low, 1e-6) + low
        move[:, :, :7] += state[:, None, :7]
        return move

def shake(batch):                       # 배울 때만: 사진을 살짝 바꿔서 통째로 못 외우게 하기
    for k, name in PHOTOS.items():
        x = batch[name]
        if k != 'hand':                 # 바깥 카메라 2대는 조금 잘라서 다시 키우기
            rows = []
            for one in x:
                n = int(torch.randint(int(224 * (1 - CROP)) + 1, 225, ()))
                a, b = torch.randint(0, 225 - n, (2,)).tolist()
                rows.append(torch.nn.functional.interpolate(one[None, :, a:a + n, b:b + n],
                    size=(224, 224), mode='bilinear', align_corners=False))
            x = torch.cat(rows)
        bright, strong = (1 + LIGHT * (2 * torch.rand(2, len(x), 1, 1, 1) - 1)).to(x.device)
        x = x * bright                  # 밝기, 그다음 진하기
        middle = x.mean((1, 2, 3), keepdim=True)
        batch[name] = ((x - middle) * strong + middle).clamp(0, 1)

# ===== 3. 관절 각도 7개 → 손끝이 있는 곳 (⏭️ 넘어가기, Franka 설계 숫자) =====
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

# ===== 4. 배우기 (가장 중요!) =====
def save(path, value):                  # 저장하다 꺼져도 전 파일이 안 깨지게
    torch.save(value, path + '.tmp')
    os.replace(path + '.tmp', path)

def moments(action, starts):            # 시범마다: 손이 홀더 위에 막 도착하는 순간
    found = []
    for a, b in zip(starts, np.r_[starts[1:], len(action)]):
        grab = a + np.where(action[a:b, 7] < 0.02)[0][0]       # 집게를 닫는 순간
        spot = hand_box(action[a:grab + 1, :7].astype(float))[0][:, :2]
        near = np.linalg.norm(spot - spot[-1], axis=1) < 0.003
        found.append(a + len(near) - np.argmin(near[::-1]))    # 그때부터는 계속 3mm 안
    return np.array(found)

def check(robot, pages, count):         # 배운 장면에서, 도착할 곳을 1초 전에 얼마나 잘 맞히나
    starts = np.r_[0, np.unique(pages.end)[:-1] + 1]
    goal = moments(pages.action, starts)[:count]
    first = np.maximum(goal - (CHUNK - 1), starts[:count])      # 1초 전 (아직 가는 중)
    answers = []
    with torch.random.fork_rng(devices=[0]):    # 학습의 주사위는 안 건드리기
        torch.manual_seed(SEED)
        for k in range(0, len(goal), 4):
            i, j = first[k:k + 4], goal[k:k + 4]
            answers.append(robot.act({c: pages.photo[c][i] for c in PHOTOS}, pages.state[i])[np.arange(len(i)), j - i])
    robot.net.train()
    gap = (hand_box(np.concatenate(answers)[:, :7].astype(float))[0]
        - hand_box(pages.action[goal, :7].astype(float))[0]) * 100
    flat = np.linalg.norm(gap[:, :2], axis=1)
    print(f'  [확인] 도착할 곳에서 빗나간 거리: 보통 {np.median(flat):.1f} cm, 가장 큰 것 '
        f'{flat.max():.1f} cm, 1 cm 안에 {(flat < 1).sum()}/{len(flat)}', flush=True)

def learn(test, steps, stop):           # steps: 계획의 끝, stop: 이번에 멈출 곳
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    pages = Book()
    limits = pages.limits()
    demos = 10 if NAME == 'ten' else len(pages.info['starts']) - 1
    print(f'로봇 {NAME}: 시범 {demos}개, {pages.n}장면으로 배우기', flush=True)
    robot = Robot(limits, pages.info['task'])
    size = sum(p.numel() for p in robot.memo.values())
    print(f'모델 준비 끝, 새로 배울 숫자 {size:,}개', flush=True)
    assert size == 53_282_816           # 배울 곳이 빠지거나 더 들어가면 멈춤
    tool = torch.optim.AdamW(robot.memo.values(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.01)
    dice, done, spent = np.random.default_rng(SEED), 0, 0.0
    last = f'{out}/last.pt'
    if not test:
        os.makedirs(out, exist_ok=True)
        plan = dict(limits=limits, task=pages.info['task'], demos=demos, photos=PHOTOS,
            chunk=CHUNK, steps=steps)
        if os.path.exists(last):        # 이어서 할 때는 처음과 같은 숫자여야 함
            assert json.load(open(f'{out}/setting.json')) == plan, '처음에 정한 횟수와 다름'
        json.dump(plan, open(f'{out}/setting.json', 'w'), indent=1)
        if os.path.exists(last):        # 전에 하다 멈췄으면 이어서 하기
            old = torch.load(last, map_location='cpu', weights_only=False)
            robot.load_memo(old['memo'])
            tool.load_state_dict(old['tool'])
            dice.bit_generator.state = old['dice']
            torch.set_rng_state(old['cpu'])
            torch.cuda.set_rng_state(old['gpu'])
            done, spent = old['step'], old['spent']
            print(f'{done}번부터 이어서', flush=True)
    robot.net.train()
    torch.cuda.reset_peak_memory_stats()
    began, recent = time.time(), []
    for step in range(done + 1, stop + 1):
        if step == 6:
            warm = time.time()          # 처음 5번은 느려서 시간 재기에서 빼기
        for group in tool.param_groups:
            slow = 0.1 + 0.9 * (1 + np.cos(np.pi * step / steps)) / 2   # 끝으로 갈수록 섬세하게
            group['lr'] = RATE * min(1, step / 200) * slow              # 처음에도 살살
        total = 0.0
        for _ in range(COLLECT):
            i = dice.integers(pages.n, size=BATCH)
            batch = robot.look({k: pages.photo[k][i] for k in PHOTOS}, pages.state[i])
            shake(batch)
            batch['action'] = torch.from_numpy(robot.scale(pages.answer(i), 'action')).cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, _ = robot.net(batch)      # 얼마나 틀렸나
            (loss / COLLECT).backward()
            total += loss.item() / COLLECT
        pull = torch.nn.utils.clip_grad_norm_(robot.memo.values(), 1.0, error_if_nonfinite=True)
        assert np.isfinite(total) and pull > 0
        tool.step()                             # 틀린 만큼 조금 고치기
        tool.zero_grad(set_to_none=True)
        recent.append(total)
        if test and step == 20:         # 중간에 확인하고도 계속 배울 수 있는지 보기
            pause = time.time()
            check(robot, pages, 8)
            warm += time.time() - pause
        now = spent + time.time() - began
        if step % (10 if test else 50) == 0:
            left = (stop - step) * (time.time() - began) / (step - done) / 3600
            print(f'{step}/{stop}  틀린 정도 {np.mean(recent):.4f}'
                f'  지난 시간 {now / 3600:.2f}  남은 시간 {left:.1f}', flush=True)
            if not test:
                with open(f'{out}/history.csv', 'a') as f:
                    f.write(f'{step},{np.mean(recent):.5f},{now:.0f}\n')
            recent = []
        if not test and (step % 500 == 0 or step == stop):
            memo = {k: v.detach().cpu() for k, v in robot.memo.items()}
            save(last, dict(memo=memo, tool=tool.state_dict(), dice=dice.bit_generator.state,
                cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state(), step=step, spent=now))
            if step % 2000 == 0 or step == stop:
                save(f'{out}/memo_{step}.pt', memo)     # 나중에 시험 볼 것
                check(robot, pages, 110)     # A와 똑같은 시범 110개로 확인
    if test:
        each = (time.time() - warm) / (steps - 5)
        most = torch.cuda.max_memory_reserved() / 2**30
        print(f'한 번 고치는 데 {each:.2f}초, 메모리 최대 {most:.1f} GB')
        for hours in (6, 12, 16):
            print(f'  {hours}시간이면 약 {int(hours * 3600 / each):,}번 배움')
        print('시험 끝! 3090에서 배울 수 있음')
    else:
        print('학습 끝!')

if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in ('B', 'C', 'ten') or not (sys.argv[2] == 'test' or sys.argv[2].isdigit()):
        sys.exit('python train.py C test  또는  python train.py C 12000')
    NAME = sys.argv[1]
    book, out = f'{base}/data/' + ('A' if NAME == 'ten' else NAME), f'{base}/models/{NAME}'
    if sys.argv[2] == 'test':
        try:
            learn(True, 30, 30)
        except torch.OutOfMemoryError:
            sys.exit('메모리가 모자람! 다른 프로그램이 GPU를 쓰는지 nvidia-smi로 보기')
    else:
        learn(False, TOTAL, int(sys.argv[2]))
