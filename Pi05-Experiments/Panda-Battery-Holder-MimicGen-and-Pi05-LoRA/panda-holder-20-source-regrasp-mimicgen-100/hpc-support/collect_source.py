"""Physically execute seed demonstrations in the two-table Panda scene."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from xenoarm.envs.robosuite_multi import RobosuiteMultiRobotEnv, TASKS


TASK = "pick_place_battery_holder_two_tables"
INSTRUCTION = TASKS[TASK]["instruction"]
ENV = {"backend": "robosuite", "robot": "panda", "task": TASK, "resolution": 128}
DOWN = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])


def pose(position, rotation):
    matrix = np.eye(4)
    matrix[:3, 3], matrix[:3, :3] = position, rotation
    return matrix


def single_demo(env, seed, pad_height, offset_x, frames=None):
    env.reset(seed)
    raw = env.raw
    robot = raw.robots[0]
    sim = raw.sim
    gripper = robot.gripper
    [holder] = raw.objects
    holder_id = raw.obj_body_id[holder.name]
    site = gripper.important_sites["grip_site"]
    pads = gripper.important_geoms["left_fingerpad"] + gripper.important_geoms["right_fingerpad"]
    actions, states, ee_poses, object_poses, targets, lift_signals = [], [], [], [], [], []
    initial = sim.data.body_xpos[holder_id].copy()
    holder_rotation = sim.data.body_xmat[holder_id].reshape(3, 3).copy()
    target = raw.right_table_top()
    airborne_steps = 0
    lift_confirmed = False
    history = {}

    def center():
        return np.mean([sim.data.get_geom_xpos(pad) for pad in pads], axis=0)

    offset = sim.data.get_site_xmat(site).T @ (center() - sim.data.get_site_xpos(site))
    width = holder_rotation[:, 1]
    yaw = np.arctan2(width[1], width[0]) - np.pi / 2
    candidates = [Rotation.from_rotvec([0, 0, yaw + i * np.pi]).as_matrix() @ DOWN for i in (0, 1)]
    rotation = min(candidates, key=lambda orient: Rotation.from_matrix(orient @ sim.data.get_site_xmat(site).T).magnitude())

    def move(pad_target, grip, steps):
        nonlocal airborne_steps, lift_confirmed
        site_target = pad_target - rotation @ offset
        for index in range(steps):
            site_pos = sim.data.get_site_xpos(site).copy()
            site_rot = sim.data.get_site_xmat(site).copy()
            position_error = site_target - site_pos
            rotation_error = Rotation.from_matrix(rotation @ site_rot.T).as_rotvec()
            action = np.r_[np.clip(position_error / .05, -.42, .42),
                           np.clip(rotation_error / .5, -.24, .24), grip]
            states.append(sim.get_state().flatten().copy())
            ee_poses.append(pose(site_pos, site_rot))
            object_poses.append(pose(sim.data.body_xpos[holder_id], sim.data.body_xmat[holder_id].reshape(3, 3)))
            lift_signals.append(int(lift_confirmed))
            actions.append(action)
            if frames is not None and (len(actions) - 1) % 5 == 0:
                frames.append(np.concatenate(list(env.render().values()), axis=1))
            env.step(action)
            controller = robot.controller
            targets.append(pose(controller.goal_pos, controller.goal_ori))
            lifted = sim.data.body_xpos[holder_id, 2] - initial[2] >= 0.04
            held = raw._check_grasp(gripper, holder)
            airborne_steps = airborne_steps + 1 if lifted and held else 0
            lift_confirmed |= airborne_steps >= 3
            if index + 1 >= steps // 2 and np.linalg.norm(pad_target - center()) < .004:
                break

    pickup = initial + offset_x * holder_rotation[:, 0]
    pickup[2] = raw.bin1_pos[2] + .02 + pad_height
    above = pickup + [0, 0, .125]
    move(above, -1, 95)
    move(pickup, -1, 75)
    history["before_closing_pad_m"] = center().tolist()
    history["before_closing_target_m"] = pickup.tolist()
    move(pickup, 1, 45)
    history["after_closing_held"] = bool(raw._check_grasp(gripper, holder))
    move(above, 1, 70)
    history["after_lifting_held"] = bool(raw._check_grasp(gripper, holder))
    if lift_confirmed and history["after_lifting_held"]:
        relative_grip = center() - sim.data.body_xpos[holder_id]
        mid = np.array([.49, 0, .96])
        release = target + [0, 0, -holder.bottom_offset[2] + .007] + relative_grip
        above_target = release + [0, 0, .125]
        move(mid, 1, 95)
        move(above_target, 1, 100)
        move(release, 1, 70)
        move(release, -1, 45)
        move(above_target, -1, 65)
    result = {"seed": seed, "steps": len(actions), "grasped_and_lifted": bool(lift_confirmed),
              "placed": bool(lift_confirmed and env.success({"kind": "native"})),
              "object_start_m": initial.tolist(), "object_end_m": env.object_position("batteryholder").tolist(),
              **history}
    data = dict(actions=np.array(actions), states=np.array(states), eef_pose=np.array(ee_poses),
                holder_pose=np.array(object_poses), target_pose=np.array(targets),
                lift=np.array(lift_signals), table_pose=pose(target, np.eye(3)))
    return result, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--attempts", type=int, default=24)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = RobosuiteMultiRobotEnv({**ENV, "cameras": False})
    options = [(height, offset) for height in (.010, .009, .011, .012) for offset in (.006, -.018)]
    successes = 0
    try:
        for index in range(args.attempts):
            seed = 10000 + index
            height, offset = options[index % len(options)]
            report, data = single_demo(env, seed, height, offset)
            print(json.dumps({**report, "pad_height_m": height, "grasp_x_m": offset}), flush=True)
            if not report["placed"]:
                continue
            np.savez_compressed(args.out / f"seed-{seed}.npz", **data)
            if successes == 0:
                (args.out / "first_success.json").write_text(json.dumps({
                    "seed": seed, "pad_height_m": height, "grasp_x_m": offset, **report,
                }, indent=2) + "\n")
            successes += 1
            if successes == args.count:
                break
    finally:
        env.close()
    if successes != args.count:
        raise RuntimeError(f"Collected {successes}/{args.count} physically successful source demonstrations")


if __name__ == "__main__":
    main()
