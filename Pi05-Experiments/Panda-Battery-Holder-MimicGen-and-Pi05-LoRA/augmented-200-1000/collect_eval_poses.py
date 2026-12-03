"""Recover the original and evaluation reset poses for geometry-level comparison."""
import json
import os
from pathlib import Path

import h5py
import numpy as np
from xenoarm.envs.robosuite_multi import RobosuiteMultiRobotEnv


def pose(xyz, rotation):
    return dict(xyz=list(map(float, xyz)), yaw=float(np.arctan2(rotation[1, 0], rotation[0, 0])))


def main():
    root = Path(__file__).resolve().parent
    out = root / "assessment"
    out.mkdir(exist_ok=True)
    original = {}
    with h5py.File(os.environ["HOLDER_SOURCE"]) as file:
        for episode in file["data"].values():
            transform = episode["datagen_info/object_poses/holder"][0]
            np.testing.assert_allclose(transform[:3, 3], episode.attrs["initial_position_world_m"], atol=1e-7, rtol=0)
            original[int(episode.attrs["seed"])] = pose(transform[:3, 3], transform[:3, :3])
    reference = root.parent / "holder_pi05_10demo"
    assert set(original) == set(json.loads((reference / "train_stats.json").read_text())["seeds"])
    env = RobosuiteMultiRobotEnv(dict(robot="panda", task="pick_place_battery_holder_two_tables",
                                      resolution=128, cameras=True))
    evaluation = {}
    try:
        for seed in [70000, 70001, *range(50)]:
            env.reset(seed)
            xyz = env.object_position("batteryholder").copy()
            rotation = env.raw.sim.data.get_body_xmat(env.raw.objects[0].root_body).reshape(3, 3)
            measured = pose(xyz, rotation)
            if seed >= 70000:
                saved = json.loads((root / "attempts" / f"{seed}.json").read_text())
                np.testing.assert_allclose(xyz, saved["start"], atol=1e-7, rtol=0)
                diff = measured["yaw"] - saved["yaw"]
                assert abs(np.arctan2(np.sin(diff), np.cos(diff))) < 1e-7
            else:
                record = json.loads((reference / "episodes" / f"{seed}.json").read_text())
                np.testing.assert_allclose(xyz, record["start_xyz"], atol=1e-7, rtol=0)
                evaluation[seed] = measured
    finally:
        env.close()
    dest = out / "poses.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(original=original, evaluation=evaluation), indent=2))
    tmp.replace(dest)
    print("Verified 10 original poses, 50 eval reset positions and 2 independent yaw controls.", flush=True)


if __name__ == "__main__":
    main()
