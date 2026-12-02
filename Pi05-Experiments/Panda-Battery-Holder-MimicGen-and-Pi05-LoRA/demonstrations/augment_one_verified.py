"""Generate a new placement from a source HDF5, then record and verify a fresh replay."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

import generate as mg
from collect_source import INSTRUCTION
from xenoarm.envs.robosuite_multi import CAMERAS


def record(path, trial, actions, initial_state, end):
    replay = mg.Simulation(cameras=True)
    try:
        replay.seed = trial["seed"]
        replay.reset()
        raw = replay.env.raw
        np.testing.assert_allclose(raw.sim.get_state().flatten(), initial_state, rtol=0, atol=1e-8)
        with h5py.File(path, "x") as h:
            h.attrs.update(seed=replay.seed, source_type="mimicgen_from_scripted_sources",
                           instruction=INSTRUCTION, control_hz=raw.control_freq,
                           source_demo_indices=trial["source_indices"])
            h.create_dataset("actions", data=actions)
            h.create_dataset("initial_state", data=initial_state)
            obs = h.create_group("observations")
            length = len(actions)
            views = {cam: obs.create_dataset(cam, (length, 128, 128, 3), dtype="u1",
                                             chunks=(1, 128, 128, 3), compression="lzf") for cam in CAMERAS}
            joint = obs.create_dataset("joint_pos", (length, 7), dtype="f8")
            gripper = obs.create_dataset("gripper_qpos", (length, 2), dtype="f8")
            for t, action in enumerate(actions):
                before = replay.env.observe()
                joint[t] = before["robot0_joint_pos"]
                gripper[t] = before["robot0_gripper_qpos"]
                for cam, stream in views.items():
                    stream[t] = replay.env.camera_image(cam)
                replay.step(action)
            actual_end = replay.env.object_position("batteryholder")
            np.testing.assert_allclose(actual_end, end, rtol=0, atol=1e-6)
            if not replay.is_success()["task"]:
                raise ValueError("Replay did not lift and place the holder")
            h.attrs.update(replay_lifted=True, replay_placed=True)
    finally:
        replay.env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=52000)
    p.add_argument("--max-attempts", type=int, default=16)
    args = p.parse_args()
    with h5py.File(args.source, "r") as h:
        demos = [h["data"][f"demo_{i}"] for i in range(len(h["data"]))]
        source_seeds = [int(g.attrs["seed"]) for g in demos]
        positions = np.array([g.attrs["initial_position_world_m"][:2] for g in demos])
    trials = []
    for seed in range(args.seed, args.seed + args.max_attempts):
        mg.setup_worker(args.source, len(source_seeds))
        try:
            row, actions, initial = mg.generate(seed)
            end = mg.simulator.env.object_position("batteryholder").copy()
        finally:
            mg.simulator.env.close()
        row["source_seeds"] = [source_seeds[i] for i in row["source_indices"]]
        row["nearest_source_xy_distance_m"] = float(np.linalg.norm(positions - row["start_m"][:2], axis=1).min())
        trials.append(row)
        print(json.dumps(row), flush=True)
        if not row["success"] or row["nearest_source_xy_distance_m"] < 1e-5:
            continue
        out = args.out / f"Panda_Holder_MimicGen_seed{seed}.h5"
        record(out, row, actions, initial, end)
        report = dict(source=args.source.name, source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                      source_count=len(source_seeds), source_provenance="scripted",
                      attempts=trials, file=out.name, end_m=end.tolist(), replay_lifted=True,
                      replay_placed=True, input_alignment="external and wrist RGB before actions[t]")
        (args.out / "verified.json").write_text(json.dumps(report, indent=2))
        print("VERIFIED", out.name, flush=True)
        return
    raise RuntimeError("No new successful placement within the attempt budget")


if __name__ == "__main__":
    main()
