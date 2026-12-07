"""Expand raw human or scripted source demonstrations with NVlabs MimicGen."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import h5py
import numpy as np
from mimicgen.configs.task_spec import MG_TaskSpec
from mimicgen.datagen.data_generator import DataGenerator
from mimicgen.env_interfaces.robosuite import RobosuiteInterface

from collect_source import ENV, pose
from xenoarm.envs.robosuite_multi import RobosuiteMultiRobotEnv


def prepare_source(folder, output):
    sources = sorted(folder.glob("seed-*.npz"))
    if not sources:
        raise ValueError(f"No source demonstrations found in {folder}")
    with h5py.File(output, "x") as h5:
        group = h5.create_group("data")
        for index, path in enumerate(sources):
            with np.load(path, allow_pickle=False) as source:
                trajectory = group.create_group(f"demo_{index}")
                actions = source["actions"]
                lift = source["lift"]
                assert len(actions) == len(lift) and lift[0] == 0 and lift[-1] == 1
                trajectory.attrs["source_file"] = path.name
                trajectory.create_dataset("actions", data=actions)
                info = trajectory.create_group("datagen_info")
                info.create_dataset("eef_pose", data=source["eef_pose"])
                info.create_dataset("target_pose", data=source["target_pose"])
                info.create_dataset("gripper_action", data=actions[:, 6:7])
                objects = info.create_group("object_poses")
                objects.create_dataset("holder", data=source["holder_pose"])
                objects.create_dataset("table", data=np.broadcast_to(source["table_pose"], (len(actions), 4, 4)))
                signals = info.create_group("subtask_term_signals")
                signals.create_dataset("lift", data=lift)
    return len(sources)


class BatteryInterface(RobosuiteInterface):
    def __init__(self, simulator):
        super().__init__(simulator.env.raw)
        self.simulator = simulator

    def get_object_poses(self):
        return {
            "holder": self.get_object_pose(self.env.objects[0].root_body, "body"),
            "table": pose(self.env.right_table_top(), np.eye(3)),
        }

    def get_subtask_term_signals(self):
        return {"lift": int(self.simulator.lifted)}


class Simulation:
    def __init__(self, cameras=False):
        self.env = RobosuiteMultiRobotEnv({**ENV, "cameras": cameras})
        self.holder = self.env.raw.objects[0]
        self.seed = None

    def reset(self):
        self.env.reset(self.seed)
        self.source_position = self.env.object_position("batteryholder")
        self.lift_steps = 0
        self.lifted = False
        np.random.seed(self.seed + 400_000)

    def get_state(self):
        return {"states": self.env.raw.sim.get_state().flatten().copy()}

    def get_observation(self):
        # Frames are saved by replaying successful actions at the recorded simulator state.
        return {}

    def step(self, action):
        self.env.step(action)
        raw = self.env.raw
        pos = raw.sim.data.get_body_xpos(self.holder.root_body)
        held = raw._check_grasp(raw.robots[0].gripper, self.holder)
        self.lift_steps = self.lift_steps + 1 if held and pos[2] >= self.source_position[2] + .04 else 0
        self.lifted |= self.lift_steps >= 3

    def is_success(self):
        return {"task": self.lifted and self.env.success({"kind": "native"})}


def setup_worker(source, source_count):
    global simulator, adapter, generator
    simulator = Simulation()
    adapter = BatteryInterface(simulator)
    spec = MG_TaskSpec()
    spec.add_subtask(
        object_ref="holder", subtask_term_signal="lift", subtask_term_offset_range=(0, 0),
        selection_strategy="nearest_neighbor_object", selection_strategy_kwargs={"nn_k": min(2, source_count)},
        num_interpolation_steps=12,
    )
    spec.add_subtask(
        object_ref="table", subtask_term_signal=None, selection_strategy="random",
        num_interpolation_steps=16,
    )
    generator = DataGenerator(spec, str(source), demo_keys=[f"demo_{i}" for i in range(source_count)])


def generate(seed):
    simulator.seed = seed
    generated = generator.generate(
        env=simulator, env_interface=adapter, select_src_per_subtask=False,
        transform_first_robot_pose=False, interpolate_from_last_target_pose=True,
    )
    return {
        "seed": seed, "success": bool(generated["success"] and simulator.is_success()["task"]),
        "lifted": bool(simulator.lifted), "steps": len(generated["actions"]),
        "source_indices": np.asarray(generated["src_demo_inds"]).tolist(),
        "start_m": simulator.source_position.tolist(),
    }, generated["actions"], generated["initial_state"]["states"]


def collect(sources, output, count, max_attempts, workers, seed):
    output.mkdir(parents=True, exist_ok=False)
    source = output / "source.hdf5"
    total = prepare_source(sources, source)
    accepted = []
    attempts = 0
    print(f"MIMICGEN_START source_demos={total} target={count}", flush=True)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=setup_worker, initargs=(source, total),
    ) as pool, (output / "attempts.jsonl").open("w") as log:
        for start in range(seed, seed + max_attempts, workers):
            futures = [pool.submit(generate, trial) for trial in range(start, min(start + workers, seed + max_attempts))]
            for future in futures:
                row, actions, state = future.result()
                attempts += 1
                if row["success"] and len(accepted) < count:
                    path = output / f"seed-{row['seed']}.npz"
                    np.savez_compressed(path, actions=actions, initial_state=state)
                    accepted.append({**row, "file": path.name})
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(f"MIMICGEN {len(accepted)}/{count} success {attempts} attempts last={row['seed']} lift={row['lifted']}", flush=True)
            if len(accepted) == count:
                break

    (output / "manifest.json").write_text(json.dumps({
        "source_demonstrations": total, "attempts": attempts,
        "episodes": accepted,
    }, indent=2) + "\n")
    if len(accepted) != count:
        raise RuntimeError(f"MimicGen physically accepted {len(accepted)}/{count} demonstrations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--max-attempts", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=30000)
    args = parser.parse_args()
    collect(args.sources, args.output, args.count, args.max_attempts, args.workers, args.seed)
