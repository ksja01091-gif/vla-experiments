"""Generate five scene variations per template and replay the actions independently."""
import hashlib
import json
import random
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np
from collect20 import DATA, ROOT, TABLE_HALF, configure, save
from collect_source import INSTRUCTION
import generate as mg
from xenoarm.envs.robosuite_multi import CAMERAS


def initialize(seed):
    np.random.seed(seed)
    random.seed(seed+400000)


def layout(row,seed,scale):
    rng=np.random.default_rng(seed)
    yaw=row["yaw_deg"]+scale*rng.uniform(-12,12)
    rad=np.deg2rad(yaw)
    c,s=abs(np.cos(rad)),abs(np.sin(rad))
    bound=np.asarray(TABLE_HALF[:2])-np.array([[c,s],[s,c]])@[.081,.036]-.005
    xy=np.array(row["xy_offset_m"])+scale*rng.uniform([-.032,-.019],[.032,.019])
    # Reflect a proposal back into bounds to avoid accumulating samples on one edge.
    xy=bound-np.abs(np.mod(xy+bound,4*bound)-2*bound)
    return yaw,xy


def make_generator(index,steps,bridge):
    spec=mg.MG_TaskSpec()
    spec.add_subtask(object_ref="holder",subtask_term_signal="lift",subtask_term_offset_range=(0,0),
                     selection_strategy="random",num_interpolation_steps=steps)
    spec.add_subtask(object_ref="table",subtask_term_signal=None,selection_strategy="random",num_interpolation_steps=bridge)
    return mg.DataGenerator(spec,str(DATA/"mimicgen_sources.hdf5"),demo_keys=[f"demo_{index}"])


def correction(actions):
    closed=actions[:,6]>0
    idx=np.flatnonzero(closed[1:]!=closed[:-1])+1
    return idx.tolist()


def far_from_test(start,yaw):
    poses=json.loads((ROOT/"reference_poses.json").read_text())["evaluation"]
    assert len(poses)==50
    # Reject a pose matching the held-out set within 1 mm and one degree.
    return not any(np.linalg.norm(np.asarray(start)[:2]-row["xyz"][:2]) < .001 and
                   abs(np.angle(np.exp(1j*(np.deg2rad(yaw)-row["yaw"])))) < np.deg2rad(1)
                   for row in poses.values())


def verify_and_record(path,rec,actions,initial,end):
    seed,yaw,xy=rec["seed"],rec["yaw_deg"],rec["xy"]
    initialize(seed)
    sim=mg.Simulation(cameras=True)
    changes=correction(actions)
    recovery=rec["recovery"]
    assert len(changes)==(4 if recovery else 2)
    length=len(actions)
    try:
        configure(sim.env,yaw,xy)
        sim.seed=seed
        sim.reset()
        np.testing.assert_allclose(sim.get_state()["states"],initial,rtol=0,atol=1e-8)
        raw=sim.env.raw
        g=raw.robots[0].gripper
        pads=g.important_geoms["left_fingerpad"]+g.important_geoms["right_fingerpad"]
        centers=[]
        held=np.zeros(length,dtype=bool)
        with h5py.File(path,"w") as h:
            h.attrs.update(seed=seed,source_seed=rec["source_seed"],source_demo_index=rec["index"],
                           recovery=recovery,yaw_deg=yaw,xy_offset_m=xy,control_hz=raw.control_freq,
                           instruction=INSTRUCTION)
            h.create_dataset("initial_state",data=initial)
            h.create_dataset("actions",data=actions)
            obs=h.create_group("observations")
            stream={cam:obs.create_dataset(cam,(length,128,128,3),dtype="u1",compression="lzf",chunks=(1,128,128,3)) for cam in CAMERAS}
            joints=obs.create_dataset("joint_pos",(length,7),dtype="f8")
            grip=obs.create_dataset("gripper_qpos",(length,2),dtype="f8")
            for t,action in enumerate(actions):
                pre=sim.env.observe()
                joints[t]=pre["robot0_joint_pos"]
                grip[t]=pre["robot0_gripper_qpos"]
                for cam in CAMERAS:
                    stream[cam][t]=sim.env.camera_image(cam)
                if t in changes:
                    centers.append(np.mean([raw.sim.data.get_geom_xpos(p) for p in pads],axis=0))
                sim.step(action)
                held[t]=raw._check_grasp(g,sim.holder)
            if not sim.is_success()["task"]:
                raise ValueError("independent replay failed to lift and place")
            np.testing.assert_allclose(sim.env.object_position("batteryholder"),end,rtol=0,atol=1e-6)
            mask=np.ones(length,dtype=bool)
            if recovery:
                first,reopen,second,release=changes
                delta=float(np.linalg.norm((centers[2]-centers[0])[:2]))
                if held[reopen-1] or delta<.02 or not np.any(held[second:release]):
                    raise ValueError("no verified miss, recenter, and regrasp")
                rec["correction_xy_m"]=delta
                mask[:reopen]=False
            h.create_dataset("held_after_action",data=held)
            h.create_dataset("bc_target_mask",data=mask)
            h.attrs.update(replay_lifted=True,replay_placed=True)
            for cam in CAMERAS:
                assert np.std(stream[cam][0])>1 and np.any(stream[cam][0]!=stream[cam][-1])
            rec.update(changes=changes,bc_targets=int(mask.sum()),replay_placed=True,replay_lifted=True)
    finally:
        sim.env.close()


def generate_one(job):
    index,slot=job
    accepted=ROOT/"accepted"/f"{index:02d}-{slot}.json"
    if accepted.exists():
        return json.loads(accepted.read_text())
    template=json.loads((DATA/"manifest.json").read_text())["episodes"][index]
    recovery=template["recovery"]
    interp=(8,12,18,24,30)[slot]
    generator=None
    current_setting=None
    for attempt in range(120):
        seed=9400000+index*10000+slot*1000+attempt
        log=ROOT/"attempts"/f"{seed}.json"
        if log.exists() and not json.loads(log.read_text()).get("accepted"):
            continue
        if shutil.disk_usage(ROOT).free<2*2**30:
            raise RuntimeError("less than 2 GiB free")
        # Some source grasps are near the physical edge of the reachable zone.
        # Keep their quota, gradually shrinking the perturbation only after misses.
        scale=(1.,.70,.45,.30)[min(attempt//6,3)]
        setting=(interp,16) if attempt<8 else ([(8,8),(3,3),(1,1)][(attempt//4)%3])
        if setting!=current_setting:
            generator=make_generator(index,*setting)
            current_setting=setting
        yaw,xy=layout(template,seed,scale)
        initialize(seed)
        sim=mg.Simulation()
        try:
            configure(sim.env,yaw,xy)
            sim.seed=seed
            gen=generator.generate(env=sim,env_interface=mg.BatteryInterface(sim),select_src_per_subtask=False,
                                   transform_first_robot_pose=False,interpolate_from_last_target_pose=True)
            actions=np.asarray(gen["actions"])
            initial=np.asarray(gen["initial_state"]["states"])
            row=dict(seed=seed,index=index,slot=slot,source_seed=template["seed"],recovery=recovery,attempt=attempt+1,
                     steps=len(actions),start=sim.source_position.tolist(),yaw_deg=float(yaw),xy=xy.tolist(),
                     source_file=f"demo_{index}",instruction=INSTRUCTION,
                     initial_hash=hashlib.sha256(initial.tobytes()).hexdigest(),interpolation_steps=setting,
                     perturbation_scale=scale,accepted=False)
            end=sim.env.object_position("batteryholder").copy()
            success=bool(gen["success"] and sim.is_success()["task"])
            np.testing.assert_allclose(sim.source_position[:2],sim.env.raw.bin1_pos[:2]+xy,rtol=0,atol=.0005)
        finally:
            sim.env.close()
        row.update(generation_success=success,independent_pose=far_from_test(row["start"],yaw))
        if success and row["independent_pose"] and len(correction(actions))==(4 if recovery else 2):
            partial=ROOT/"data"/f"{seed}.partial.h5"
            try:
                verify_and_record(partial,row,actions,initial,end)
            except (ValueError,AssertionError) as err:
                row["verification_error"]=str(err)
                partial.unlink(missing_ok=True)
            else:
                partial.replace(ROOT/"data"/f"{seed}.h5")
                row.update(accepted=True,file=f"data/{seed}.h5")
        save(log,row)
        if row["accepted"]:
            save(accepted,row)
            print("VERIFIED",index,slot,seed,"recovery",recovery,flush=True)
            return row
    raise RuntimeError(f"no verified augmentation for source {index}, slot {slot}")


def main():
    for p in ("accepted","data","attempts"):
        (ROOT/p).mkdir(exist_ok=True)
    jobs=[(i,slot) for slot in range(5) for i in range(20)]
    with ProcessPoolExecutor(8) as pool:
        futures={pool.submit(generate_one,job):job for job in jobs}
        for fut in as_completed(futures):
            fut.result()
    rows=[json.loads(p.read_text()) for p in sorted((ROOT/"accepted").glob("*.json"))]
    assert len(rows)==100 and len(set(r["initial_hash"] for r in rows))==100
    assert sorted(Counter(r["index"] for r in rows).values())==[5]*20
    assert sum(r["recovery"] for r in rows)==50
    save(ROOT/"dataset100.json",dict(source_count=20,generated=100,verified_episodes=rows,
         attempts=len(list((ROOT/"attempts").glob("*.json"))),total_frames=sum(r["steps"] for r in rows),
         eligible_bc_targets=sum(r["bc_targets"] for r in rows)))
    print("COMPLETE 100/100",flush=True)


if __name__=="__main__":
    main()
