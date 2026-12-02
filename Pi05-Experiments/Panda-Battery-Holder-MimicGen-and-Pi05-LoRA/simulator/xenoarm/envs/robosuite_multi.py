"""One robosuite task, four proposal arms (Panda/FR3 stand-in, UR5e, Kinova Gen3, LBR iiwa).

The action is the robot-independent OSC end-effector delta
``[dx, dy, dz, drx, dry, drz, gripper]`` in [-1, 1] (+1 = close), so the same
policy interface drives every arm. Each observation also carries the inputs the
proposal's foundation model is conditioned on: wrist 6-axis force/torque, camera
intrinsics/extrinsics and the robot description (joint limits, MJCF hash).
"""

import hashlib
from functools import partial
from pathlib import Path

import numpy as np

ROBOTS = {
    # Proposal name -> robosuite model. robosuite 1.4 has no FR3 model; Panda is the stand-in.
    "panda": "Panda",
    "ur5e": "UR5e",
    "kinova_gen3": "Kinova3",
    "iiwa": "IIWA",
}
TASKS = {
    "pick_place_can": {
        "env": "PickPlaceCan",
        "instruction": "pick up the can and place it in its bin",
        "objects": ("can",),
    },
    # MimicGen "Pick Place D0" (mimicgen.envs.robosuite.pick_place.PickPlace_D0): robosuite
    # PickPlace with all four objects, z-rotation at reset limited to 0–90° instead of 360°.
    # Success: every object in its bin (robosuite _check_success); partial score: objects in
    # their bins / 4 at the end of the episode (final_metrics).
    "pick_place": {
        "env": "PickPlace",
        "instruction": "put the milk, bread, cereal and can into their matching bins",
        "objects": ("milk", "bread", "cereal", "can"),
        "z_rotation": (0.0, np.pi / 2),
    },
}
TASKS["pick_place_right_table"] = {
    **TASKS["pick_place"],
    "env": "PickPlaceRightTable",
    "instruction": "Move all four objects (milk, bread, cereal, and can) onto the flat table. You can move them in any order.",
}
TASKS["pick_place_battery_holder_right_table"] = {
    **TASKS["pick_place_right_table"],
    "env": "PickPlaceBatteryHolderRightTable",
    "instruction": "Pick up the black battery holder and place it on the flat table.",
    "objects": ("batteryholder",),
}
TASKS["pick_place_battery_holder_conveyor"] = {
    **TASKS["pick_place_battery_holder_right_table"],
    "env": "PickPlaceBatteryHolderConveyor",
    "instruction": "Pick up the black battery holder from the green supply box and place it on the nearest green conveyor belt.",
}
TASKS["pick_place_battery_holder_two_tables"] = {
    **TASKS["pick_place_battery_holder_right_table"],
    "env": "PickPlaceBatteryHolderTwoTables",
    "instruction": "Pick up the black battery holder from the light wooden table and place it on the dark table on the other side of the robot.",
}
RIGHT_TABLE_TASKS = {
    "pick_place_right_table", "pick_place_battery_holder_right_table", "pick_place_battery_holder_conveyor",
    "pick_place_battery_holder_two_tables",
}
CAMERAS = ("agentview", "robot0_eye_in_hand")


class LazyObservation(dict):
    """Observation whose camera images are rendered on first read.

    robosuite renders every camera on every control step, but the policy reads images only
    when it replans (every ``replan_steps``) and media every ``frame_stride`` steps. On the
    server's software EGL two 256² cameras cost ~230 ms per step against ~11 ms of physics, so
    most of an evaluation was spent rendering frames nobody looked at.
    """

    def __init__(self, values, images):
        super().__init__(values)
        self._images = images  # key -> zero-argument renderer

    def __missing__(self, key):
        if key not in self._images:
            raise KeyError(key)
        self[key] = image = self._images.pop(key)()
        return image

    def __contains__(self, key):
        return super().__contains__(key) or key in self._images

    def get(self, key, default=None):
        return self[key] if key in self else default


def gripper_open_fraction(qpos, ranges, open_at_reset):
    """Map any gripper's first joint to 1=open, 0=closed using its joint limits."""
    low, high = ranges[0]
    value = float(np.clip((qpos[0] - low) / max(high - low, 1e-9), 0.0, 1.0))
    return value if open_at_reset else 1.0 - value


class RobosuiteMultiRobotEnv:
    action_dim = 7

    def __init__(self, config):
        from . import use_first_egl_device

        use_first_egl_device()  # before robosuite: it checks the render device at import
        import robosuite as suite
        from robosuite.controllers import load_controller_config

        robot = config.get("robot", "panda")
        if robot not in ROBOTS:
            raise ValueError(f"robot must be one of {sorted(ROBOTS)}")
        task = config.get("task", "pick_place_can")
        if task not in TASKS:
            raise ValueError(f"task must be one of {sorted(TASKS)}")
        env_name = TASKS[task]["env"]
        if task == "pick_place_right_table":
            from .pick_place_right_table import PickPlaceRightTable

            env_name = PickPlaceRightTable.__name__
        elif task == "pick_place_battery_holder_right_table":
            from .pick_place_battery_holder import PickPlaceBatteryHolderRightTable

            env_name = PickPlaceBatteryHolderRightTable.__name__
        elif task == "pick_place_battery_holder_conveyor":
            from .pick_place_battery_holder_conveyor import PickPlaceBatteryHolderConveyor

            env_name = PickPlaceBatteryHolderConveyor.__name__
        elif task == "pick_place_battery_holder_two_tables":
            from .pick_place_battery_holder_two_tables import PickPlaceBatteryHolderTwoTables

            env_name = PickPlaceBatteryHolderTwoTables.__name__
        self.robot_name, self.task_name = robot, task
        self.resolution = config.get("resolution", 256)
        self.render_cameras = config.get("cameras", True)
        self.raw = suite.make(
            env_name,
            robots=ROBOTS[robot],
            controller_configs=load_controller_config(default_controller="OSC_POSE"),
            has_renderer=False,
            has_offscreen_renderer=self.render_cameras,
            use_camera_obs=self.render_cameras,
            camera_names=list(CAMERAS),
            camera_heights=self.resolution,
            camera_widths=self.resolution,
            ignore_done=True,
            hard_reset=False,
            reward_shaping=False,
        )
        self._limit_object_rotation(TASKS[task].get("z_rotation"))
        self._frames = {}  # camera -> image of the current state (cleared on every state change)
        if self.render_cameras:
            from robosuite import macros
            from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

            self._row_order = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
            for camera in CAMERAS:  # rendered on read instead (LazyObservation)
                self.raw.modify_observable(f"{camera}_image", "enabled", False)
        self.settle_steps = config.get("settle_steps", 10)
        self.goal = None
        self._obs = None

    # --- XenoArm environment protocol -------------------------------------------------
    def reset(self, seed):
        # robosuite's placement samplers draw from the global NumPy generator.
        np.random.seed(seed)
        self._obs = self.raw.reset()
        for _ in range(self.settle_steps):
            self._obs, *_ = self.raw.step(np.r_[np.zeros(6), -1.0])
        self._frames = {}
        if self.task_name in RIGHT_TABLE_TASKS:
            self._right_table_streaks = dict.fromkeys(TASKS[self.task_name]["objects"], 0)
            self._grasp_streaks = self._right_table_streaks.copy()
            self._grasped = set()
        robot = self.raw.robots[0]
        self._gripper_ranges = self._gripper_joint_ranges()
        first = self._obs["robot0_gripper_qpos"][0]
        low, high = self._gripper_ranges[0]
        self._open_at_reset = (first - low) / max(high - low, 1e-9) > 0.5
        # The wrist sensor reads gripper weight at rest; zero it so values are contact forces.
        self.ft_bias = np.r_[robot.ee_force, robot.ee_torque].astype(np.float64)
        self.initial_state_hash = hashlib.sha256(
            np.asarray(self.raw.sim.get_state().flatten()).tobytes()
        ).hexdigest()
        return self.observe()

    def observe(self):
        obs = dict(self._obs)
        robot = self.raw.robots[0]
        obs["robot0_joint_pos"] = np.asarray(self.raw.sim.data.qpos[robot._ref_joint_pos_indexes]).copy()
        obs["xenoarm_force_torque"] = np.r_[robot.ee_force, robot.ee_torque] - self.ft_bias
        obs["xenoarm_gripper_open"] = gripper_open_fraction(
            obs["robot0_gripper_qpos"], self._gripper_ranges, self._open_at_reset
        )
        obs["xenoarm_target_pos"] = self.target_position()
        obs["xenoarm_base_pos"] = np.asarray(
            self.raw.sim.data.get_body_xpos(robot.robot_model.root_body)).copy()
        if not self.render_cameras:
            return obs
        return LazyObservation(obs, {f"{c}_image": partial(self.camera_image, c) for c in CAMERAS})

    def camera_image(self, camera):
        """What robosuite's camera observable returns (raw orientation), rendered once per state."""
        if camera not in self._frames:
            image = self.raw.sim.render(camera_name=camera, width=self.resolution,
                                        height=self.resolution, depth=False)
            self._frames[camera] = image[::self._row_order]
        return self._frames[camera]

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (7,) or np.any(np.abs(action) > 1.0001):
            raise ValueError("OSC actions must be 7D within [-1, 1]")
        self._obs, *_ = self.raw.step(action)
        self._frames = {}
        if self.task_name in RIGHT_TABLE_TASKS:
            for name, resting in self.raw.right_table_placements().items():
                self._right_table_streaks[name] = self._right_table_streaks[name] + 1 if resting else 0
            gripper = self.raw.robots[0].gripper
            for obj in self.raw.objects:
                held = self.raw._check_grasp(gripper, obj)
                name = obj.name.lower()
                self._grasp_streaks[name] = self._grasp_streaks[name] + 1 if held else 0
                if self._grasp_streaks[name] >= 3:
                    self._grasped.add(name)

    def set_goal(self, goal):
        if goal.get("kind", "native") != "native":
            raise ValueError("robosuite tasks support only their native success predicate")
        self.goal = goal

    def success(self, goal):
        if self.task_name in RIGHT_TABLE_TASKS:
            return all(self.objects_placed().values())
        return bool(self.raw._check_success())

    def diagnostics(self):
        return {"collision": None, "object_drop": None, "coordination_failure": None}

    def simulation_time(self):
        return float(self.raw.sim.data.time)

    def render(self, *, width=960, height=540):
        if not self.render_cameras:
            return {}
        return {
            f"{self.robot_name} agentview": self.camera_image("agentview")[::-1, ::-1].copy(),
            f"{self.robot_name} wrist": self.camera_image("robot0_eye_in_hand")[::-1, ::-1].copy(),
        }

    def close(self):
        self.raw.close()

    # --- task helpers ---------------------------------------------------------------
    def _limit_object_rotation(self, z_rotation):
        """robosuite 1.4.0's PickPlace has no ``z_rotation`` argument (1.4.1 added it for
        MimicGen), so the range goes onto its object sampler. Reset keeps that sampler
        (hard_reset=False), and the sampler draws from the global NumPy generator as before."""
        if z_rotation is None:
            return
        sampler = self.raw.placement_initializer.samplers["CollisionObjectSampler"]
        sampler.rotation = tuple(float(v) for v in z_rotation)

    def object_position(self, name="can"):
        obj = self.raw.objects[self.raw.object_to_id[name.lower()]]
        return np.asarray(self._obs[f"{obj.name}_pos"]).copy()

    def objects_placed(self):
        """Report each object's placement according to the selected task."""
        if self.task_name in RIGHT_TABLE_TASKS:
            return {
                name: steps >= self.raw.placement_hold_steps
                for name, steps in self._right_table_streaks.items()
            }
        out = {}
        for name in TASKS[self.task_name]["objects"]:
            i = self.raw.object_to_id[name]
            body = self.raw.obj_body_id[self.raw.objects[i].name]
            out[name] = not self.raw.not_in_bin(self.raw.sim.data.body_xpos[body], i)
        return out

    def final_metrics(self):
        """pick_place_can: 위치·자세 오차 (kickoff 2.6). pick_place: objects placed (부분 점수)."""
        if self.task_name == "pick_place" or self.task_name in RIGHT_TABLE_TASKS:
            placed = self.objects_placed()
            metrics = {"objects_placed": int(sum(placed.values())),
                       "objects_placed_fraction": sum(placed.values()) / len(placed),
                       **{f"placed_{k}": int(v) for k, v in placed.items()}}
            if self.task_name in RIGHT_TABLE_TASKS:
                metrics["objects_grasped"] = len(self._grasped)
                metrics.update({f"grasped_{name}": int(name in self._grasped) for name in placed})
            return metrics
        return self.can_pose_metrics()

    def can_pose_metrics(self):
        """위치·자세 오차 at the end of an episode (kickoff 2.6), in meters and radians.

        xy/z: can position vs. the center of its target bin; tilt: angle between the can's axis
        and vertical (a tipped-over can is a poor placement even when the success check passes).
        """
        position, target = self.object_position(), self.target_position()
        quat = np.asarray(self._obs["Can_quat"], dtype=np.float64)  # xyzw
        x, y, z, w = quat / np.linalg.norm(quat)
        axis_z = np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)])
        return {
            "object_target_xy_error_m": float(np.linalg.norm(position[:2] - target[:2])),
            "object_target_z_error_m": float(abs(position[2] - target[2])),
            "object_tilt_rad": float(np.arccos(np.clip(axis_z[2], -1.0, 1.0))),
        }

    def target_position(self, name="can"):
        if self.task_name in RIGHT_TABLE_TASKS:
            return self.raw.right_table_top()
        return np.asarray(self.raw.target_bin_placements[self.raw.object_to_id[name]]).copy()

    def _gripper_joint_ranges(self):
        model = self.raw.sim.model
        robot = self.raw.robots[0]
        return [tuple(model.jnt_range[model.joint_name2id(j)]) for j in robot.gripper.joints]

    def metadata(self):
        """Static per-episode conditioning: robot description and camera parameters."""
        from robosuite.utils.camera_utils import (
            get_camera_extrinsic_matrix,
            get_camera_intrinsic_matrix,
        )

        robot = self.raw.robots[0]
        model = self.raw.sim.model
        mjcf = Path(robot.robot_model.file)
        joints = robot.robot_joints
        cameras = {}
        for name in CAMERAS:
            cameras[name] = {
                "intrinsic": get_camera_intrinsic_matrix(
                    self.raw.sim, name, self.resolution, self.resolution
                ).tolist(),
                "extrinsic_world_from_camera": get_camera_extrinsic_matrix(self.raw.sim, name).tolist(),
                "image_orientation": "raw robosuite (upside down); converters rotate 180 degrees",
            }
        return {
            "robot": {
                "name": self.robot_name,
                "robosuite_model": ROBOTS[self.robot_name],
                "arm_dof": len(joints),
                "joint_names": list(joints),
                "joint_limits": [list(map(float, model.jnt_range[model.joint_name2id(j)])) for j in joints],
                "gripper": type(robot.gripper).__name__,
                "gripper_joint_limits": [list(map(float, r)) for r in self._gripper_ranges],
                "base_pos": list(map(float, self.raw.sim.data.get_body_xpos(robot.robot_model.root_body))),
                "mjcf_file": mjcf.name,
                "mjcf_sha256": hashlib.sha256(mjcf.read_bytes()).hexdigest(),
                "description_format": "MJCF (robosuite); URDF to be supplied for real robots",
            },
            "cameras": cameras,
            "force_torque": {
                "frame": "robosuite gripper force sensor, world-aligned",
                "units": "N, N*m",
                "bias_subtracted": [float(v) for v in self.ft_bias],
            },
            "task": self.task_name,
            "instruction": TASKS[self.task_name]["instruction"],
            "target_pos": self.target_position().tolist(),
        }
