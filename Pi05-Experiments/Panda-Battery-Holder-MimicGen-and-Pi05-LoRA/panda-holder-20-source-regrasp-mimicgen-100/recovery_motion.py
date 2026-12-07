"""Collect a failed first attempt and an observable correction in the Panda scene."""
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


def single_demo(env, seed, pad_height, offset_x, route):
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

    def move(pad_target, grip, steps, speed=.42):
        nonlocal airborne_steps, lift_confirmed
        site_target = pad_target - rotation @ offset
        for index in range(steps):
            site_pos = sim.data.get_site_xpos(site).copy()
            site_rot = sim.data.get_site_xmat(site).copy()
            position_error = site_target - site_pos
            rotation_error = Rotation.from_matrix(rotation @ site_rot.T).as_rotvec()
            action = np.r_[np.clip(position_error / .05, -speed, speed),
                           np.clip(rotation_error / .5, -.24, .24), grip]
            states.append(sim.get_state().flatten().copy())
            ee_poses.append(pose(site_pos, site_rot))
            object_poses.append(pose(sim.data.body_xpos[holder_id], sim.data.body_xmat[holder_id].reshape(3, 3)))
            lift_signals.append(int(lift_confirmed))
            actions.append(action)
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
    # Each route has its own approach side, clearance and approach speed.
    # Offsets are expressed in the holder frame, so different yaws rotate the path.
    side = holder_rotation @ np.r_[route["offset_xy_m"], 0.]
    via = pickup + side + [0, 0, route["clearance_m"]]
    if "staging_xyz_m" in route:
        # Approach the far side through a central, elevated waypoint before descending.
        move(np.array(route["staging_xyz_m"]), -1, 115, .46)
    move(via, -1, route["approach_steps"], route["speed"])
    mid_descent = pickup + .45 * side + [0, 0, .048]
    move(mid_descent, -1, 65, route["speed"])
    err = holder_rotation @ np.array(route["error_local_m"])
    miss = pickup + err
    move(miss, -1, route["attempt_steps"], route["speed"])
    history["first_close_step"] = len(actions)
    first_pad = center().copy()
    move(miss, 1, route["miss_close_steps"])
    history["miss_held_at_end"] = bool(raw._check_grasp(gripper, holder))
    history["miss_end_step"] = len(actions)
    move(miss + [0, 0, .018], -1, 48)
    # Re-localize the holder after contact rather than recalling its initial pose.
    pickup[:2] += sim.data.body_xpos[holder_id,:2] - initial[:2]
    above = pickup + [0, 0, .125]
    move(pickup + [0, 0, .045], -1, 65, route["speed"])
    move(pickup, -1, 80, route["speed"])
    history["second_close_step"] = len(actions)
    history["correction_xy_m"] = float(np.linalg.norm((center()-first_pad)[:2]))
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
