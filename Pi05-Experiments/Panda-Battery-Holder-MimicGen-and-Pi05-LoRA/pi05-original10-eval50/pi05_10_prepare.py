"""Verify the ten original demonstrations and export full-resolution training arrays."""
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import h5py
import numpy as np


def main(source, out):
    manifest = json.loads((source / "manifest.json").read_text())
    rows = manifest["episodes"]
    seeds = [r["seed"] for r in rows]
    assert len(set(seeds)) == len(rows) == 10 and set(seeds).isdisjoint(range(50))
    assert not manifest["human_teleoperated"]
    arrays = {k: [] for k in ("state", "action", "external", "wrist", "end")}
    offset = 0
    for row in rows:
        stem = f'seed-{row["seed"]}'
        with np.load(source / "sources" / (stem + ".npz")) as ds, h5py.File(source / "rgb" / (stem + ".h5")) as im:
            actions = ds["actions"].astype("f4")
            length = len(actions)
            assert row["replay_lift"] and row["replay_place"] and length == row["steps"]
            assert actions.shape == (length, 7) and np.isfinite(actions).all() and abs(actions).max() < 1.0001
            state = np.column_stack([im["joint_pos"][:], im["gripper_qpos"][:]]).astype("f4")
            assert state.shape == (length, 9) and np.isfinite(state).all()
            arrays["state"].append(state)
            arrays["action"].append(actions)
            for key, camera in (("external", "agentview"), ("wrist", "robot0_eye_in_hand")):
                assert im[camera].shape == (length, 128, 128, 3) and im[camera].dtype == np.uint8
                arrays[key].append(im[camera][:])
            offset += length
            arrays["end"].append(np.full(length, offset - 1))
    stats = {"seeds": seeds, "frames": offset, "provenance": manifest["provenance"]}
    for key, chunks in arrays.items():
        a = np.concatenate(chunks)
        np.save(out / (key + ".npy"), a)
        if key in ("state", "action"):
            stats[key] = [a.min(0).tolist(), a.max(0).tolist()]
    (out / "train_stats.json").write_text(json.dumps(stats, indent=2))
    print("verified dataset", stats["seeds"], offset, flush=True)
    # The policy environment uses CPython 3.12; install its tokenizer into this run only.
    wheels = json.loads((out / "sp-wheel.json").read_text())["urls"]
    wheel = next(w for w in wheels if "cp312-cp312-manylinux" in w["filename"] and "x86_64" in w["filename"])
    target = out / wheel["filename"]
    urllib.request.urlretrieve(wheel["url"], target)
    assert hashlib.sha256(target.read_bytes()).hexdigest() == wheel["digests"]["sha256"]
    with zipfile.ZipFile(target) as z:
        z.extractall(out / "deps")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
