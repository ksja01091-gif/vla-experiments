"""Replay Panda commands and UR5e-retargeted commands from each recorded UR5e start."""
import argparse
import hashlib
import json

import h5py
import numpy as np
import robosuite
from mimicgen.envs.robosuite.stack import Stack_D0  # noqa: F401 — registers the environment


def replay(metadata, demo, actions):
    settings = dict(metadata["env_kwargs"])
    settings.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, ignore_done=True)
    env = robosuite.make(metadata["env_name"], **settings)
    try:
        env.reset()
        xml = demo.attrs["model_file"]
        if isinstance(xml, bytes):
            xml = xml.decode()
        env.reset_from_xml_string(env.edit_model_xml(xml))
        env.sim.reset()
        initial = demo["states"][0]
        env.sim.set_state_from_flattened(initial.copy())
        env.sim.forward()
        actual = env.sim.get_state().flatten()
        np.testing.assert_allclose(actual, initial, rtol=0, atol=1e-9)

        first_success = None
        success = False
        grasped = False
        for step, action in enumerate(actions, 1):
            env.step(action)
            grasped |= bool(env._check_grasp(gripper=env.robots[0].gripper, object_geoms=env.cubeA))
            success = bool(env._check_success())
            if success and first_success is None:
                first_success = step
        return {
            "initial_hash": hashlib.sha256(actual.tobytes()).hexdigest(),
            "grasped": grasped,
            "first_success": first_success,
            "final_success": success,
            "steps": len(actions),
        }
    finally:
        env.close()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source")
parser.add_argument("ur5e_demos")
args = parser.parse_args()

with h5py.File(args.source) as source, h5py.File(args.ur5e_demos) as target:
    original = source["data/demo_0/actions"][:]
    data = target["data"]
    metadata = json.loads(data.attrs["env_args"])
    if metadata["env_name"] != "Stack_D0" or metadata["env_kwargs"]["robots"] != ["UR5e"]:
        raise ValueError("Expected UR5e Stack D0 demonstrations")
    for episode in sorted(data):
        demo = data[episode]
        direct = replay(metadata, demo, original)
        retargeted = replay(metadata, demo, demo["actions"][:])
        assert direct["initial_hash"] == retargeted["initial_hash"]
        print(json.dumps({"episode": episode, "panda_direct": direct, "retargeted": retargeted}))
