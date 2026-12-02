"""Train a randomly initialized robomimic image BC-RNN-GMM and export one fixed checkpoint."""
from collections import OrderedDict
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from robomimic.models.policy_nets import RNNGMMActorNetwork
import robomimic.utils.obs_utils as Obs

CAMERAS = ("agentview", "robot0_eye_in_hand")
SEQ, BATCH, UPDATES = 10, 8, 2000
HIDDEN, LAYERS = 400, 2


class Deployed(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, front, wrist, arm, hidden, cell):
        observations = {"agentview": front, "robot0_eye_in_hand": wrist, "arm": arm}
        # The official low-noise GMM rollout still samples the mixture mode.
        action, (hidden, cell) = self.policy.forward_step(observations, rnn_state=(hidden, cell))
        return action.clamp(-1, 1), hidden, cell


def main(data, out):
    seed = 777
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    assert torch.cuda.is_available()
    obs_spec = {"low_dim": ["arm"], "rgb": list(CAMERAS)}
    Obs.initialize_obs_utils_with_obs_specs({"obs": obs_spec})
    shapes = OrderedDict([(cam, (3, 64, 64)) for cam in CAMERAS] + [("arm", (9,))])
    raw = dict(core_class=None, core_kwargs={}, obs_randomizer_class=None, obs_randomizer_kwargs={})
    rgb = dict(**raw)
    rgb.update(core_class="VisualCore",
               core_kwargs=dict(backbone_class="ResNet18Conv", backbone_kwargs=dict(pretrained=False),
                                pool_class="SpatialSoftmax", pool_kwargs=dict(num_kp=32), feature_dimension=64))
    policy = RNNGMMActorNetwork(obs_shapes=shapes, ac_dim=7, mlp_layer_dims=(),
                                rnn_hidden_dim=HIDDEN, rnn_num_layers=LAYERS, rnn_kwargs={}, num_modes=5,
                                encoder_kwargs={"rgb": rgb, "low_dim": raw}).cuda()
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
    rows = json.loads((data / "training_manifest.json").read_text())
    arrays = {key: [] for key in [*CAMERAS, "arm", "actions"]}
    starts, offset = [], 0
    for row in rows:
        with np.load(data / f'seed-{row["seed"]}.npz') as src:
            for key in arrays:
                arrays[key].append(src[key])
            starts.extend(range(offset, offset + row["steps"] - SEQ + 1))
            offset += row["steps"]
    tensors = {key: torch.from_numpy(np.concatenate(values)).cuda() for key, values in arrays.items()}
    starts = torch.tensor(starts, device="cuda")
    steps = torch.arange(SEQ, device="cuda")
    begin = time.monotonic()
    print(f"Training on {torch.cuda.get_device_name()} | {offset} time points, {UPDATES} updates", flush=True)
    for step in range(1, UPDATES + 1):
        indices = starts[torch.randint(len(starts), (BATCH,), device="cuda")][:, None] + steps
        obs = {cam: tensors[cam][indices].permute(0, 1, 4, 2, 3).float().div_(255.) for cam in CAMERAS}
        obs["arm"] = tensors["arm"][indices]
        loss = -policy.forward_train(obs).log_prob(tensors["actions"][indices]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0:
            value = loss.item()
            if not np.isfinite(value):
                raise ValueError(f"Nonfinite loss at {step}")
            print(f"train {step}/{UPDATES} nll={value:.4f} elapsed={time.monotonic()-begin:.1f}s", flush=True)
    torch.cuda.synchronize()
    stats = dict(train_seed=seed, steps=UPDATES, batch=BATCH, seq_len=SEQ, total_source_steps=offset,
                 lr=1e-4, hidden=HIDDEN, layers=LAYERS, model="robomimic RNNGMMActorNetwork; ResNet18 per camera",
                 task="single battery holder, opposite table", epochs_protocol="fixed final checkpoint",
                 train_seconds=time.monotonic()-begin, vram_mib=torch.cuda.max_memory_allocated()/2**20)
    torch.save(policy.state_dict(), out / "bc_rnn_gmm.pt")
    model = Deployed(policy.cpu().eval()).eval()
    args = (torch.zeros(1,3,64,64), torch.zeros(1,3,64,64), torch.zeros(1,9),
            torch.zeros(LAYERS,1,HIDDEN), torch.zeros(LAYERS,1,HIDDEN))
    with torch.inference_mode():
        traced = torch.jit.trace(model, args, check_trace=False)
        torch.manual_seed(55)
        original = model(*args)
        torch.manual_seed(55)
        for a, b in zip(original, traced(*args)):
            torch.testing.assert_close(a, b)
        traced.save(str(out / "policy.ts"))
    (out / "training.json").write_text(json.dumps(stats, indent=2))
    print("Checkpoint verified", stats, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
