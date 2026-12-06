"""Prepare one public Panda Stack D0 episode and configs for official MimicGen."""
import argparse
import copy
import json
from pathlib import Path

import h5py

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("mimicgen_checkout", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()

template = args.mimicgen_checkout / "mimicgen/exps/templates/robosuite/stack.json"
base_config = json.loads(template.read_text(encoding="utf-8"))
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=False)
source_copy = output / "panda_demo0_source.hdf5"

with h5py.File(args.source) as source, h5py.File(source_copy, "x") as target:
    source_data = source["data"]
    episode = source_data["demo_0"]
    data = target.create_group("data")
    data.attrs["env_args"] = source_data.attrs["env_args"]
    data.attrs["total"] = len(episode["actions"])
    target_episode = data.create_group("demo_0")
    target_episode.attrs.update(episode.attrs)
    for field in ("actions", "states"):
        target_episode.create_dataset(field, data=episode[field][:])

for robot in ("UR5e", "IIWA", "Kinova3"):
    key = robot.lower()
    config = copy.deepcopy(base_config)
    experiment = config["experiment"]
    experiment.update(name=f"panda_demo0_to_{key}", seed=7, render_video=False, log_every_n_attempts=1)
    experiment["source"].update(dataset_path=str(source_copy), n=1)
    experiment["generation"].update(path=str(output), num_trials=5, guarantee=False, keep_failed=True)
    experiment["task"].update(name="Stack_D0", robot=robot, gripper="Robotiq85Gripper")
    config["obs"].update(collect_obs=True, camera_names=[])
    for subtask in config["task"]["task_spec"].values():
        subtask["selection_strategy_kwargs"]["nn_k"] = 1
        subtask["action_noise"] = 0.0
    (output / f"{key}.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
