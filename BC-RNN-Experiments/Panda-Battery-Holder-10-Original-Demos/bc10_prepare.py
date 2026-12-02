"""Prepare exactly the ten verified pre-action camera/state/action recordings."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np


def main(source, out):
    manifest = json.loads((source / "manifest.json").read_text())
    rows = manifest["episodes"]
    seeds = [int(row["seed"]) for row in rows]
    assert len(set(seeds)) == len(rows) == 10 and not manifest["human_teleoperated"]
    assert set(seeds).isdisjoint(range(50))
    out.mkdir(exist_ok=True)
    for row in rows:
        name = f'seed-{row["seed"]}'
        with np.load(source / "sources" / f"{name}.npz") as src, h5py.File(source / "rgb" / f"{name}.h5") as rgb:
            action = src["actions"].astype("f4")
            assert row["replay_lift"] and row["replay_place"] and len(action) == row["steps"]
            assert action.shape == (len(action), 7) and np.isfinite(action).all() and np.abs(action).max() <= 1.0001
            arrays = {"actions": action, "arm": np.column_stack((rgb["joint_pos"][:], rgb["gripper_qpos"][:])).astype("f4")}
            for camera in ("agentview", "robot0_eye_in_hand"):
                assert rgb[camera].shape == (len(action), 128, 128, 3)
                arrays[camera] = rgb[camera][:, ::2, ::2, :].copy()
            np.savez(out / f"{name}.npz", **arrays)
    (out / "training_manifest.json").write_text(json.dumps(rows, indent=2))
    print("Verified 10 original scripted episodes:", seeds, "total steps:", sum(r["steps"] for r in rows), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
