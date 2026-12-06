"""Rebuild only the image cache for updates 2001–4000, with the original seed stream."""
import hashlib
import json
from pathlib import Path
import shutil

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "panda_holder_pi05_wide10_aug100_200_20261205"
BASELINE = PARENT / "pi05_aug100_rank32"
ORIGINAL = ROOT.parent / "panda_holder_pi05_wide10_r32_s777_2k_eval50_20261205"
VIEWS = {"external": "agentview", "wrist": "robot0_eye_in_hand"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    baseline = json.loads((BASELINE / "training.json").read_text())
    assert (baseline["step"], baseline["seed"], baseline["batch_size"], baseline["rank"]) == (2000, 777, 8, 32)
    stats = json.loads((BASELINE / "train_stats.json").read_text())
    original = json.loads((ORIGINAL / "train_stats.json").read_text())
    seeds = json.loads((PARENT / "dataset100.json").read_text())["seeds"]
    assert len(seeds) == 100 and len(original["seeds"]) == 10
    assert stats["seeds"] == original["seeds"] + seeds
    assert len(set(stats["seeds"])) == 110
    end = np.load(BASELINE / "end.npy", mmap_mode="r")
    rng = np.random.default_rng(777)
    first_ids = rng.integers(len(end), size=(2000, 8))
    np.testing.assert_array_equal(np.unique(first_ids), np.load(BASELINE / "sampled.npy"))
    continuation_ids = np.unique(rng.integers(len(end), size=(2000, 8)))
    output = {}
    for key in VIEWS:
        output[key] = np.lib.format.open_memmap(ROOT / f"{key}.tmp.npy", mode="w+", dtype="u1",
            shape=(len(continuation_ids), 128, 128, 3))
    offset = len(np.load(ORIGINAL / "end.npy", mmap_mode="r"))
    first = continuation_ids.searchsorted(offset)
    for key in VIEWS:
        output[key][:first] = np.load(ORIGINAL / f"{key}.npy", mmap_mode="r")[continuation_ids[:first]]
    for seed in seeds:
        with h5py.File(PARENT / "data" / f"{seed}.h5") as source:
            assert source.attrs["seed"] == seed and source.attrs["replay_placed"]
            length = len(source["actions"])
            assert end[offset] == offset + length - 1
            lo, hi = continuation_ids.searchsorted([offset, offset + length])
            for key, view in VIEWS.items():
                frames = source["observations"][view]
                for dest in range(lo, hi):
                    output[key][dest] = frames[int(continuation_ids[dest] - offset)]
            offset += length
    assert offset == len(end)
    overlap, old_idx, new_idx = np.intersect1d(np.unique(first_ids), continuation_ids, return_indices=True)
    assert len(overlap) > 0
    for key, image in output.items():
        old = np.load(BASELINE / f"{key}.npy", mmap_mode="r")
        for start in range(0, len(overlap), 128):
            sl = slice(start, start + 128)
            np.testing.assert_array_equal(image[new_idx[sl]], old[old_idx[sl]])
        image.flush()
        (ROOT / f"{key}.tmp.npy").replace(ROOT / f"{key}.npy")
    np.save(ROOT / "sampled.npy", continuation_ids)
    for name in ("base", "deps", "state.npy", "action.npy", "end.npy", "train_stats.json"):
        link = ROOT / name
        if not link.exists():
            link.symlink_to((BASELINE / name).resolve(strict=True))
    for name in ("pi05_10_eval.py", "failure_stages.py"):
        shutil.copyfile(BASELINE / name, ROOT / name)
    policy = (BASELINE / "pi05_10_policy.py").read_text()
    assert policy.count("STEPS = 2000\n") == 1
    (ROOT / "pi05_10_policy.py").write_text(policy.replace("STEPS = 2000\n", "STEPS = 4000\n"))
    resume = ROOT / "train-resume.pt"
    if not resume.exists():
        shutil.copyfile(BASELINE / resume.name, ROOT / "initial-resume.tmp")
        (ROOT / "initial-resume.tmp").replace(resume)
    protocol = dict(baseline=str(BASELINE), original=10, augmented=100, steps=[2000,4000],
        batch=8, seed=777, rank=32, training_frames=len(end), extra_draws=16000,
        distinct_continuation_frames=len(continuation_ids), bitwise_verified_overlap=len(overlap),
        eval_seeds=list(range(50)), manifest_sha256=digest(PARENT / "dataset100.json"),
        normalization_sha256=digest(BASELINE / "train_stats.json"),
        initial_checkpoint_sha256=digest(BASELINE / "train-resume.pt"),
        eval_code_sha256=digest(BASELINE / "pi05_10_eval.py"))
    (ROOT / "prepared.tmp").write_text(json.dumps(protocol, indent=2))
    (ROOT / "prepared.tmp").replace(ROOT / "prepared.json")
    print("Prepared continuation on the same 110 demonstrations", flush=True)


if __name__ == "__main__":
    main()
