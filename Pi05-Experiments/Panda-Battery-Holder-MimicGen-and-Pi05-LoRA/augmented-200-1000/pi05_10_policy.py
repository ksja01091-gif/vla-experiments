"""Fine-tune the pretrained LeRobot PI05 port and serve its actions for MuJoCo."""
import argparse
import hashlib
import json
import os
import random
import select
import time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import sentencepiece
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

CAM = ["observation.images.base_0_rgb", "observation.images.left_wrist_0_rgb"]
TASK = "Pick up the battery holder and place it on the opposite table."
SEED = 777
STEPS = 2000
BATCH = 8
CHUNK = 50
REPLAN = 10


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


class HolderPolicy:
    def __init__(self, root):
        self.root = root
        stats = json.loads((root / "train_stats.json").read_text())
        self.bounds = {k: np.asarray(stats[k], dtype=np.float32) for k in ("state", "action")}
        self.tok = sentencepiece.SentencePieceProcessor(model_file=str(root / "base/paligemma_tokenizer.model"))
        inputs = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)) for k in CAM}
        inputs["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(9,))
        outputs = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
        config = PI05Config(input_features=inputs, output_features=outputs, dtype=torch.bfloat16,
                            device="cuda", freeze_vision_encoder=True, train_expert_only=True,
                            chunk_size=CHUNK, n_action_steps=REPLAN)
        model = PI05Policy(config)
        weight = root / "base/model.safetensors"
        assert weight.stat().st_size == 14467165872
        state = model._convert_openpi_state_dict(load_file(str(weight)))
        model.load_state_dict(state, strict=True)
        del state
        targets = model._get_default_peft_targets()["target_modules"]
        self.net = get_peft_model(model, LoraConfig(r=32, lora_alpha=32, target_modules=targets, lora_dropout=0.0))
        self.trainable = {k: v for k, v in self.net.named_parameters() if v.requires_grad}
        print("Strictly loaded pretrained weights. Trainable LoRA elements:", sum(p.numel() for p in self.trainable.values()), flush=True)

    def normalized(self, x, key):
        lo, hi = self.bounds[key]
        return np.where(hi - lo > 1e-6, np.clip(2 * (x - lo) / np.maximum(hi-lo, 1e-6) - 1, -1, 1), 0)

    def observed(self, images, states):
        digit = np.digitize(self.normalized(states, "state"), np.linspace(-1, 1, 257)[:-1]) - 1
        prompts = [f"Task: {TASK}, State: {' '.join(map(str, row))};\nAction: " for row in digit]
        ids = self.tok.encode(prompts, add_bos=True)
        max_len = max(map(len, ids))
        assert max_len <= 200
        tokens = torch.zeros((len(ids), max_len), dtype=torch.long)
        mask = torch.zeros_like(tokens, dtype=torch.bool)
        for i, text in enumerate(ids):
            tokens[i, :len(text)] = torch.tensor(text)
            mask[i, :len(text)] = True
        batch = {OBS_LANGUAGE_TOKENS: tokens.cuda(), OBS_LANGUAGE_ATTENTION_MASK: mask.cuda()}
        for key, image in zip(CAM, images):
            batch[key] = torch.as_tensor(image, device="cuda").permute(0, 3, 1, 2).float().div_(255)
        return batch

    def train(self):
        root = self.root
        arrays = {k: np.load(root / (k + ".npy"), mmap_mode="r") for k in ("external","wrist","state","action","end")}
        rng = np.random.default_rng(SEED)
        opt = torch.optim.AdamW(self.trainable.values(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01)
        step0 = 0
        elapsed = 0
        path = root / "train-resume.pt"
        if path.exists():
            last = torch.load(path, map_location="cpu", weights_only=False)
            self.load_adapter(last["adapter"])
            opt.load_state_dict(last["optimizer"])
            rng.bit_generator.state = last["rng"]
            torch.cuda.set_rng_state(last["cuda_rng"])
            torch.set_rng_state(last["cpu_rng"])
            step0, elapsed = last["step"], last["elapsed"]
            del last
        self.net.train()
        start = time.monotonic()
        for step in range(step0 + 1, STEPS + 1):
            idx = rng.integers(len(arrays["end"]), size=BATCH)
            targets = np.minimum(idx[:, None] + np.arange(CHUNK), arrays["end"][idx, None])
            batch = self.observed([arrays[k][idx] for k in ("external", "wrist")], arrays["state"][idx])
            batch["action"] = torch.as_tensor(self.normalized(arrays["action"][targets], "action"), dtype=torch.float32, device="cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = self.net(batch)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(self.trainable.values(), 1, error_if_nonfinite=True)
            assert torch.isfinite(loss) and (step != 1 or grad > 0)
            opt.step()
            seconds = elapsed + time.monotonic() - start
            if step == 1 or step % 25 == 0:
                row = dict(step=step, updates=STEPS, loss=loss.item(), gradient_norm=grad.item(),
                           training_seconds=round(seconds, 2), peak_allocated_gib=round(torch.cuda.max_memory_allocated()/2**30, 2))
                with (root / "history.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(row, flush=True)
            if step % 250 == 0:
                adapter = {k: v.detach().cpu() for k,v in self.trainable.items()}
                torch.save(dict(adapter=adapter, optimizer=opt.state_dict(), rng=rng.bit_generator.state,
                                cuda_rng=torch.cuda.get_rng_state(), cpu_rng=torch.get_rng_state(), step=step,
                                elapsed=seconds), root / "resume.tmp")
                os.replace(root / "resume.tmp", path)
                if step == STEPS:
                    torch.save(adapter, root / "adapter.tmp")
                    os.replace(root / "adapter.tmp", root / "adapter.pt")
                    write_json(root / "training.json", dict(**row, pretrained="lerobot/pi05_base", seed=SEED,
                               batch_size=BATCH, rank=32, trainable_parameters=sum(p.numel() for p in self.trainable.values()),
                               chunk_size=CHUNK, replan=REPLAN, lora_modules=list(self.trainable)))

    def load_adapter(self, params):
        assert params.keys() == self.trainable.keys()
        with torch.no_grad():
            for name, p in self.trainable.items():
                p.copy_(params[name])

    @torch.inference_mode()
    def serve(self, pretrained_only=False):
        self.net.eval()
        if pretrained_only:
            print("Base evaluation: pretrained policy, adapters disabled; 10-source interface calibration", flush=True)
            with self.net.disable_adapter():
                self.serve_actions()
        else:
            self.load_adapter(torch.load(self.root / "adapter.pt", map_location="cpu", weights_only=True))
            self.serve_actions()

    def serve_actions(self):
        address = str(self.root / "policy.sock")
        # AF_UNIX requires a short path.
        address = "/tmp/holder-pi05-" + hashlib.sha256(address.encode()).hexdigest()[:16] + ".sock"
        Path(address).unlink(missing_ok=True)
        with Listener(address, family="AF_UNIX") as listener:
            os.chmod(address, 0o600)
            (self.root / "socket.txt").write_text(address)
            print("evaluation policy ready", flush=True)
            while True:
                conns = [listener.accept()]
                if select.select([listener._listener._socket], [], [], .025)[0]:
                    conns.append(listener.accept())
                while len(conns) < 8 and select.select([listener._listener._socket], [], [], 0)[0]:
                    conns.append(listener.accept())
                requests = [c.recv() for c in conns]
                try:
                    batch = self.observed([np.stack([q[k] for q in requests]) for k in ("external","wrist")],
                                          np.stack([q["state"] for q in requests]))
                    noise = torch.stack([torch.randn((CHUNK,32), device="cuda",
                             generator=torch.Generator("cuda").manual_seed(77700000 + q["seed"]*1000+q["t"])) for q in requests])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        actions = self.net.get_base_model().predict_action_chunk(batch, noise=noise)[:, :REPLAN].float().cpu().numpy()
                    assert np.isfinite(actions).all()
                    lo, hi = self.bounds["action"]
                    actions = np.clip((actions + 1) / 2, 0, 1) * (hi-lo) + lo
                    for c, a in zip(conns, actions):
                        c.send(a)
                finally:
                    for c in conns:
                        c.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("train","serve","serve-base"))
    args = ap.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    runner = HolderPolicy(Path.cwd())
    if args.mode == "serve-base":
        runner.serve(pretrained_only=True)
    else:
        getattr(runner, args.mode)()
