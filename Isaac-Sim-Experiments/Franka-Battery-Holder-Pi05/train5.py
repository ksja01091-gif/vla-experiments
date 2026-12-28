# π0.5에게 배터리 홀더 옮기기 가르치기 (3090용)
# 짧게 시험:  python train5.py test      진짜 학습:  python train5.py train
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
DEMOS = 110                             # 110 = 전부, 10 = 원본 10개만
STEPS = 12000                           # 몇 번 고칠까 (시험해 보고 같이 정하기)
BATCH = 4                               # 한 번에 몇 장면 볼까 (메모리와 관련)
COLLECT = 2                             # 몇 번 모아서 한 번 고칠까 (4 x 2 = 8장면)
RATE = 1e-4                             # 한 번에 얼마나 크게 고칠까 (학습률)
CHUNK = 50                              # 앞으로 몇 개의 명령을 맞힐까 (50개 = 2.5초)
SEED = 777

base = os.path.dirname(os.path.abspath(__file__))
book = f'{base}/pi05_data'              # convert.py가 만든 교과서
model_dir = os.path.expanduser('~/jungwon/pi05/base')
out = f'{base}/pi05_{DEMOS}'            # 배운 것을 저장할 곳
PHOTOS = {'cam4': 'observation.images.base_0_rgb',          # 집는 쪽
    'hand': 'observation.images.left_wrist_0_rgb',          # 손목
    'cam1': 'observation.images.right_wrist_0_rgb'}         # 놓는 쪽

# ===== 1. 교과서 펴기 =====
class Book:
    def __init__(self):
        self.info = json.load(open(f'{book}/info.json'))
        n = self.info['demo_frames'] if DEMOS == 10 else self.info['frames']
        self.n = n
        self.photo = {k: np.load(f'{book}/{k}.npy', mmap_mode='r') for k in PHOTOS}
        self.state = np.load(f'{book}/state.npy')[:n]
        self.action = np.load(f'{book}/action.npy')[:n]
        self.end = np.load(f'{book}/end.npy')[:n]

    def answer(self, i):                # 정답: 앞으로 50개의 명령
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
            train_expert_only=True, gradient_checkpointing=True,    # 메모리 아끼기
            chunk_size=CHUNK, n_action_steps=10))
        weights = policy._convert_openpi_state_dict(load_file(f'{model_dir}/model.safetensors'))
        policy.load_state_dict(weights, strict=True)    # 하나라도 안 맞으면 멈춤
        del weights
        # LoRA: 큰 모델은 그대로 두고, 작은 메모지만 새로 배우기
        where = policy._get_default_peft_targets()['target_modules']
        self.net = get_peft_model(policy, LoraConfig(r=32, lora_alpha=32,
            target_modules=where, lora_dropout=0.0))
        self.memo = {k: v for k, v in self.net.named_parameters() if v.requires_grad}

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

    @torch.inference_mode()
    def act(self, photos, state):       # 배운 뒤: 앞으로 50개의 명령 내놓기
        self.net.eval()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            move = self.net.get_base_model().predict_action_chunk(self.look(photos, state))
        low, high = self.limits['action']
        move = (move.float().cpu().numpy() + 1) / 2 * np.maximum(high - low, 1e-6) + low
        move[:, :, :7] += state[:, None, :7]
        return move

# ===== 3. 배우기 =====
def save(path, value):                  # 저장하다 꺼져도 전 파일이 안 깨지게
    torch.save(value, path + '.tmp')
    os.replace(path + '.tmp', path)

def learn(test):
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    pages = Book()
    limits = pages.limits()
    print(f'시범 {DEMOS}개, {pages.n}장면으로 배우기', flush=True)
    robot = Robot(limits, pages.info['task'])
    size = sum(p.numel() for p in robot.memo.values())
    print(f'모델 준비 끝, 새로 배울 숫자 {size:,}개', flush=True)
    tool = torch.optim.AdamW(robot.memo.values(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.01)
    dice, done, spent = np.random.default_rng(SEED), 0, 0.0
    steps = 30 if test else STEPS
    last = f'{out}/last.pt'
    if not test:
        os.makedirs(out, exist_ok=True)
        json.dump(dict(limits=limits, task=pages.info['task'], demos=DEMOS, photos=PHOTOS),
            open(f'{out}/setting.json', 'w'), indent=1)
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
    for step in range(done + 1, steps + 1):
        if step == 6:
            warm = time.time()          # 처음 5번은 느려서 시간 재기에서 빼기
        for group in tool.param_groups:
            group['lr'] = RATE * min(1, step / 100)     # 처음엔 살살
        total = 0.0
        for _ in range(COLLECT):
            i = dice.integers(pages.n, size=BATCH)
            batch = robot.look({k: pages.photo[k][i] for k in PHOTOS}, pages.state[i])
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
        now = spent + time.time() - began
        if step % (10 if test else 50) == 0:
            left = (steps - step) * (time.time() - began) / (step - done) / 3600
            print(f'{step}/{steps}  틀린 정도 {np.mean(recent):.4f}'
                f'  지난 시간 {now / 3600:.2f}  남은 시간 {left:.1f}', flush=True)
            if not test:
                with open(f'{out}/history.csv', 'a') as f:
                    f.write(f'{step},{np.mean(recent):.5f},{now:.0f}\n')
            recent = []
        if not test and (step % 500 == 0 or step == steps):
            memo = {k: v.detach().cpu() for k, v in robot.memo.items()}
            save(last, dict(memo=memo, tool=tool.state_dict(), dice=dice.bit_generator.state,
                cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state(), step=step, spent=now))
            if step % 2000 == 0 or step == steps:
                save(f'{out}/memo_{step}.pt', memo)     # 나중에 시험 볼 것
    if test:
        each = (time.time() - warm) / (steps - 5)
        most = torch.cuda.max_memory_reserved() / 2**30
        i = np.array([0, pages.n // 2])
        move = robot.act({k: pages.photo[k][i] for k in PHOTOS}, pages.state[i])
        assert move.shape == (2, CHUNK, 8) and np.isfinite(move).all()
        print(f'한 번 고치는 데 {each:.2f}초, 메모리 최대 {most:.1f} GB')
        for n in (2000, 6000, 12000):
            print(f'  {n}번 배우면 약 {n * each / 3600:.1f}시간')
        print('시험 끝! 3090에서 배울 수 있음')
    else:
        print('학습 끝!')

if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ('test', 'train'):
        sys.exit('python train5.py test  또는  python train5.py train')
    learn(sys.argv[1] == 'test')
