"""Prepare two nested training sets without duplicating the 1000-episode image corpus."""
import fcntl
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "holder_pi05_10demo"
VIEWS = {"external": "agentview", "wrist": "robot0_eye_in_hand"}


def prepare(n):
    out = ROOT / f"training_data_{n}"
    out.mkdir(exist_ok=True)
    seeds = json.loads((ROOT / f"dataset{n}.json").read_text())["seeds"]
    original = json.loads((BASE / "train_stats.json").read_text())
    all_seeds = original["seeds"] + seeds
    assert len(set(all_seeds)) == n+10 and not set(range(50)).intersection(all_seeds)
    state = [np.load(BASE/"state.npy")]
    action = [np.load(BASE/"action.npy")]
    end = [np.load(BASE/"end.npy")]
    spans = []
    offset = len(end[0])
    for seed in seeds:
        file = ROOT / "data" / f"{seed}.h5"
        with h5py.File(file) as h:
            a = h["actions"][:].astype("f4")
            ob = h["observations"]
            s = np.column_stack([ob["joint_pos"][:], ob["gripper_qpos"][:]]).astype("f4")
            assert h.attrs["replay_placed"] and h.attrs["replay_lifted"] and h.attrs["seed"] == seed
            assert a.shape == (len(s),7) and s.shape[1] == 9 and np.isfinite(s).all()
            assert np.isfinite(a).all() and np.abs(a).max() <= 1.0001
            assert all(ob[v].shape == (len(s),128,128,3) for v in VIEWS.values())
            action.append(a)
            state.append(s)
            spans.append((file,offset,offset+len(s)))
            offset += len(s)
            end.append(np.full(len(s),offset-1))
    stats = dict(seeds=all_seeds, frames=offset, source_count=10, generated=n)
    for name, data in (("action",action),("state",state),("end",end)):
        array = np.concatenate(data)
        np.save(out/f"{name}.npy",array)
        if name != "end":
            stats[name] = [array.min(0).tolist(),array.max(0).tolist()]
    # Exactly the frame IDs the existing seed-777 trainer draws in 2000 batches of eight.
    sampled = np.unique(np.random.default_rng(777).integers(offset, size=(2000,8)))
    np.save(out/"sampled.npy",sampled)
    images = {k:np.lib.format.open_memmap(out/f"{k}.npy",mode="w+",dtype="u1",
                        shape=(len(sampled),128,128,3)) for k in VIEWS}
    first = sampled.searchsorted(len(end[0]))
    for k in VIEWS:
        images[k][:first] = np.load(BASE/f"{k}.npy",mmap_mode="r")[sampled[:first]]
    for file, lo, hi in spans:
        a,b = sampled.searchsorted([lo,hi])
        if a == b:
            continue
        with h5py.File(file) as h:
            for k,v in VIEWS.items():
                # Individual chunk reads avoid HDF5 point-selection overhead for camera frames.
                images[k][a:b] = np.stack([h["observations"][v][int(i-lo)] for i in sampled[a:b]])
    for array in images.values():
        array.flush()
    (out/"train_stats.json").write_text(json.dumps(stats))
    print(f"Prepared {n}+10 full episodes, {offset} frames, {len(sampled)} distinct sampled images",flush=True)


def setup(n, rank):
    base = BASE if rank == 32 else ROOT.parent/"holder_pi05_10demo_rank64"
    out = ROOT/f"pi05_aug{n}_rank{rank}"
    out.mkdir(exist_ok=True)
    dataset = ROOT/f"training_data_{n}"
    for path in [base/"base",base/"deps", *dataset.glob("*.npy"),dataset/"train_stats.json"]:
        target = out/path.name
        if not target.exists():
            target.symlink_to(path.resolve(strict=True))
    evaluator = out/"pi05_10_eval.py"
    if not evaluator.exists():
        evaluator.symlink_to((ROOT/"eval_pi05_stages.py").resolve(strict=True))
    code = (base/"pi05_10_policy.py").read_text()
    # Map the full-frame ids to their losslessly cached images while retaining exact sampling.
    old = 'batch = self.observed([arrays[k][idx] for k in ("external", "wrist")], arrays["state"][idx])'
    assert code.count(old) == 1 and code.count("rng = np.random.default_rng(SEED)") == 1
    code = code.replace("rng = np.random.default_rng(SEED)",'sampled = np.load(root/"sampled.npy")\n        rng = np.random.default_rng(SEED)')
    code = code.replace(old,'image_ids = np.searchsorted(sampled, idx)\n            assert np.array_equal(sampled[image_ids], idx)\n            '+old.replace("[k][idx]","[k][image_ids]"))
    (out/"pi05_10_policy.py").write_text(code)


if __name__ == "__main__":
    n = int(sys.argv[1])
    manifest = ROOT / f"dataset{n}.json"
    signature = hashlib.sha256(manifest.read_bytes()).hexdigest()
    ready = ROOT / f"training_data_{n}" / "ready.sha256"
    with (ROOT / f"prepare_{n}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if ready.exists():
            if ready.read_text().strip() != signature:
                raise RuntimeError(f"The source manifest changed for prepared dataset {n}")
            print(f"Reusing prepared {n}+10 episodes")
        else:
            prepare(n)
            for rank in (32, 64):
                setup(n, rank)
            tmp = ready.with_suffix(".tmp")
            tmp.write_text(signature + "\n")
            tmp.replace(ready)
