"""Collect diverse successful scripted rollouts and replay them with aligned RGB."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from collect_source import ENV, RobosuiteMultiRobotEnv, single_demo


def setup(directory, cameras):
    global env, root
    root = Path(directory)
    env = RobosuiteMultiRobotEnv({**ENV, "cameras": cameras})


def collect(seed):
    report, data = single_demo(env, seed, .010, .006)
    if report["placed"]:
        np.savez_compressed(root / "candidates" / f"seed-{seed}.npz", **data)
    return report


def diverse(records, count):
    positions = np.array([record["object_start_m"][:2] for record in records])
    distances = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
    selected = [int(np.argmax(distances.max(axis=1)))]
    while len(selected) < count:
        nearest = distances[:, selected].min(axis=1)
        nearest[selected] = -1
        selected.append(int(np.argmax(nearest)))
    return [records[index] for index in sorted(selected)]


def replay(record):
    import h5py
    from xenoarm.envs.robosuite_multi import CAMERAS

    seed = record["seed"]
    directory = root / "dataset"
    name = f"seed-{seed}"
    source_path = root / "candidates" / f"{name}.npz"
    with np.load(source_path) as src, h5py.File(directory / "rgb" / f"{name}.h5", "w") as h:
        obs = env.reset(seed)
        position = env.object_position("batteryholder")
        np.testing.assert_allclose(position, record["object_start_m"], atol=1e-8, rtol=0)
        raw = env.raw
        actions, states = src["actions"], src["states"]
        length = len(actions)
        views = {cam: h.create_dataset(cam, (length, 128, 128, 3), dtype="u1",
                                      chunks=(1, 128, 128, 3), compression="lzf") for cam in CAMERAS}
        joint = h.create_dataset("joint_pos", (length, 7), dtype="f8")
        grip = h.create_dataset("gripper_qpos", (length, len(obs["robot0_gripper_qpos"])), dtype="f8")
        streak, lifted = 0, False
        max_error = 0.
        for t, action in enumerate(actions):
            max_error = max(max_error, float(np.max(np.abs(raw.sim.get_state().flatten() - states[t]))))
            for cam in views:
                views[cam][t] = env.camera_image(cam)
            joint[t] = obs["robot0_joint_pos"]
            grip[t] = obs["robot0_gripper_qpos"]
            env.step(action)
            obs = env.observe()
            held = raw._check_grasp(raw.robots[0].gripper, raw.objects[0])
            high = env.object_position("batteryholder")[2] >= position[2] + .04
            streak = streak + 1 if held and high else 0
            lifted |= streak >= 3
        placed = bool(env.success({"kind": "native"}))
        if not (lifted and placed and max_error < 1e-5):
            raise ValueError(f"Replay mismatch: {seed}, {lifted}, {placed}, {max_error}")
        h.attrs["provenance"] = "scripted, simulator-state-guided Panda OSC"
        h.attrs["sample_alignment"] = "observation[t] precedes actions[t] in sources/seed-*.npz"
        h.attrs["control_hz"] = raw.control_freq
        record.update(replay_lift=True, replay_place=True, max_abs_state_diff=max_error,
                      control_hz=raw.control_freq)
    shutil.copyfile(source_path, directory / "sources" / source_path.name)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["collect", "replay"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root = args.root
    dataset = root / "dataset"
    (root / "candidates").mkdir(exist_ok=True)
    if args.stage == "collect":
        records = []
        with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(root, False)) as pool:
            for start in range(41000, 41120, 6):
                for report in pool.map(collect, range(start, start + 6)):
                    records.append(report)
                    print(report["seed"], report["placed"], report["object_start_m"][:2], flush=True)
                (root / "attempts.json").write_text(json.dumps(records, indent=2))
                successes = [row for row in records if row["placed"]]
                if len(successes) >= 10:
                    selected = diverse(successes, 10)
                    (root / "selected.json").write_text(json.dumps(selected, indent=2))
                    return
        raise RuntimeError("Insufficient verified successful sources")
    selected = json.loads((root / "selected.json").read_text())
    for folder in ["rgb", "sources"]:
        (dataset / folder).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(root, True)) as pool:
        results = []
        for row in pool.map(replay, selected):
            results.append(row)
            print("replayed", row["seed"], row["steps"], row["max_abs_state_diff"], flush=True)
    from generate import prepare_source
    assert prepare_source(dataset / "sources", dataset / "mimicgen_sources.hdf5") == 10
    attempts = json.loads((root / "attempts.json").read_text())
    meta = dict(task=ENV["task"], robot="Panda", provenance="scripted", human_teleoperated=False,
                objects_per_episode=1, attempts=len(attempts), successes=sum(r["placed"] for r in attempts),
                sampling="seeded simulator placements; farthest-point selection in world XY among successes",
                action_space="7D normalized OSC_POSE: delta position, delta rotation, gripper command",
                cameras="128x128 uint8 RGB, robosuite observable orientation, pre-action frames",
                episodes=results)
    (dataset / "manifest.json").write_text(json.dumps(meta, indent=2))
    with (dataset / "episodes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "start_x_m", "start_y_m", "start_z_m", "steps", "replay_lift", "replay_place"])
        for r in results:
            writer.writerow([r["seed"], *r["object_start_m"], r["steps"], r["replay_lift"], r["replay_place"]])


if __name__ == "__main__":
    main()
