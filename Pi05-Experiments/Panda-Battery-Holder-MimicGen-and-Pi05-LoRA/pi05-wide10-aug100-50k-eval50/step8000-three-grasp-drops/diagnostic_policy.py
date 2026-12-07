"""Serve the original 8k model independently. Optional batching reproduces numeric inference context."""
import argparse
import os
import random
from pathlib import Path
from multiprocessing.connection import Listener
import numpy as np
import torch
import pi05_10_policy as policy


def main(ref, addr):
    random.seed(policy.SEED)
    np.random.seed(policy.SEED)
    torch.manual_seed(policy.SEED)
    runner = policy.HolderPolicy(ref)
    runner.load_adapter(torch.load(ref / "adapter.pt", map_location="cpu", weights_only=True))
    runner.net.eval()
    with Listener(addr, family="AF_UNIX") as server, torch.inference_mode():
        os.chmod(addr, 0o600)
        Path("ready").touch()
        while True:
            with server.accept() as conn:
                request = conn.recv()
                if isinstance(request, str) and request == "stop":
                    return
                q,n,extra = request
                images = [np.repeat(q[k][None], n, axis=0) for k in ("external","wrist")]
                states = np.repeat(q["state"][None], n, axis=0)
                batch = runner.observed(images, states)
                if extra:
                    for k in (policy.OBS_LANGUAGE_TOKENS,policy.OBS_LANGUAGE_ATTENTION_MASK):
                        batch[k] = torch.nn.functional.pad(batch[k],(0,extra),value=0)
                gen = torch.Generator("cuda").manual_seed(77700000+q["seed"]*1000+q["t"])
                noise = torch.randn((policy.CHUNK,32), device="cuda",generator=gen)
                noise = torch.stack([noise]*n)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    action = runner.net.get_base_model().predict_action_chunk(batch,noise=noise)[0,:10].float().cpu().numpy()
                lo,hi=runner.bounds["action"]
                result=np.clip((action+1)/2,0,1)*(hi-lo)+lo
                assert np.isfinite(result).all()
                conn.send(result)


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]),sys.argv[2])
