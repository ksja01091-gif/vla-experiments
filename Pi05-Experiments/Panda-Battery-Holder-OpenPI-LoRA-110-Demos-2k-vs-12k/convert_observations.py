import hashlib
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np
from xenoarm.data.actions import canonical_to_robosuite_osc, robosuite_osc_to_canonical
from xenoarm.envs.robosuite_multi import RobosuiteMultiRobotEnv, gripper_open_fraction

HERE = Path.cwd()
CENTERED = HERE.parent / "panda_holder_pi05_centered10_aug100_2k_20261208" / "centered"
SPLIT = CENTERED / "split-100.json"
TASK = "pick_place_battery_holder_two_tables"
OUT = HERE / "observations110"

def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(handle.read()).hexdigest()

def main():
    rows = json.loads(SPLIT.read_text())
    assert len(rows) == len({r["seed"] for r in rows}) == 110
    assert all(r["start"] == 0 for r in rows)
    env = RobosuiteMultiRobotEnv(dict(robot="panda", task=TASK, resolution=128, cameras=False))
    OUT.mkdir(exist_ok=True)
    manifest = []
    try:
        obs = env.reset(0)
        raw = env.raw
        robot = raw.robots[0]
        sim = raw.sim
        native_model = sim.model._model
        native_data = sim.data._data
        site = robot.eef_site_id
        body = sim.model.body_name2id(robot.robot_model.eef_name)
        abase = np.asarray(obs["xenoarm_base_pos"]).copy()
        arm_idx = robot._ref_joint_pos_indexes
        grip_idx = [sim.model.get_joint_qpos_addr(n) for n in robot.gripper.joints]

        def pose(q, grip):
            native_data.qpos[arm_idx] = q
            native_data.qpos[grip_idx] = grip
            mujoco.mj_kinematics(native_model, native_data)
            return native_data.site_xpos[site].copy(), native_data.xquat[body][[1,2,3,0]].copy()

        p, quat = pose(obs["robot0_joint_pos"], obs["robot0_gripper_qpos"])
        np.testing.assert_allclose(p, obs["robot0_eef_pos"], atol=1e-8)
        np.testing.assert_allclose(quat, obs["robot0_eef_quat"], atol=1e-8)
        assert np.allclose(np.asarray(robot.controller.output_max),[.05,.05,.05,.5,.5,.5])
        instruction = "Pick up the black battery holder from the light wooden table and place it on the dark table on the other side of the robot."

        for ix,row in enumerate(rows):
            source = Path(row["images"])
            origin = Path(row["actions"])
            with h5py.File(source) as f:
                data = f[row["group"]] if row["group"] else f
                joint = data["joint_pos"][:]
                gripper = data["gripper_qpos"][:]
                if "rgb_lossless" in f:
                    assert f.attrs["replay_lifted"] and f.attrs["replay_placed"]
                    assert all(cam in f["rgb_lossless"] for cam in ("agentview","robot0_eye_in_hand"))
                else:
                    assert data["agentview"].shape == data["robot0_eye_in_hand"].shape == (row["steps"],128,128,3)
            if origin.suffix == ".npz":
                with np.load(origin, allow_pickle=False) as f:
                    actions = f["actions"][:]
                    ref_eef = f["eef_pose"][:,:3,3] if "eef_pose" in f else None
            else:
                with h5py.File(origin) as f:
                    actions = f["actions"][:]
                ref_eef = None
            assert len(joint)==len(gripper)==len(actions)==row["steps"]
            assert all(np.isfinite(a).all() for a in (joint,gripper,actions))
            np.testing.assert_allclose(canonical_to_robosuite_osc(robosuite_osc_to_canonical(actions)),actions,atol=2e-6,rtol=0)
            poses=[pose(q,g) for q,g in zip(joint,gripper)]
            pos, quat = map(np.asarray,zip(*poses))
            if ref_eef is not None:
                err = float(np.max(np.linalg.norm(pos-ref_eef,axis=1)))
                print('ORIGINAL FK CHECK',row['seed'],round(err*1000,3),'mm',flush=True)
                assert err < .003, err
            opened=np.asarray([gripper_open_fraction(g,env._gripper_ranges,env._open_at_reset) for g in gripper])
            target=OUT/f"{row['seed']}.npz"
            with target.with_suffix(".tmp").open("wb") as h:
                np.savez_compressed(h,eef_pos=pos,eef_quat_xyzw=quat,joint_pos=joint,gripper_qpos=gripper,
                                    gripper_open=opened,action=actions,instruction=np.array([instruction]))
            target.with_suffix(".tmp").replace(target)
            manifest.append(dict(**row,origin="original" if ix<10 else "mimicgen",source_action_sha256=digest(origin),
                                 source_image_sha256=digest(source) if source!=origin else digest(origin),
                                 derived_state=str(target)))
            if (ix+1)%10==0: print("CONVERTED OBSERVATIONS",ix+1,"/110",flush=True)
        assert sum(r["steps"] for r in manifest)==67727
        payload=dict(task=TASK,control_hz=raw.control_freq,robot_base_pos=abase.tolist(),episodes=manifest,
                     source_split_sha256=digest(SPLIT),frames=67727)
        (OUT/"manifest.partial.json").write_text(json.dumps(payload,indent=2))
        (OUT/"manifest.partial.json").replace(OUT/"manifest.json")
    finally:
        env.close()

if __name__=="__main__":
    main()
