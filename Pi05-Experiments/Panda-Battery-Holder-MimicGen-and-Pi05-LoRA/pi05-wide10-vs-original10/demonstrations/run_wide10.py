"""Collect ten scripted, stratified battery-holder source demonstrations in MuJoCo."""
import csv
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from diverse_motion import ENV, RobosuiteMultiRobotEnv, single_demo
import holder_source_set as batch
from generate import prepare_source
from xenoarm.envs.pick_place_battery_holder_two_tables import TABLE_HALF

ROOT = Path(__file__).resolve().parent
# Zones use the usable half-width of the table *after* allowing for the rotated holder.
# name, fractions of available x/y, yaw degrees, lateral approach cm, clearance cm, speed
SLOTS = [
    ("corner-xmin-ymin", -.96, -.96, -15, (-5, 3), 16, .38),
    ("corner-xmax-ymin", .96, -.96, 68, (4, -4), 11, .48),
    ("corner-xmin-ymax", -.96, .96, 138, (-3, -4), 16, .32),
    ("corner-xmax-ymax", .96, .96, -78, (5, 2), 13, .46),
    ("edge-xmin", -.95, .00, 90, (0, 6), 18, .33),
    ("edge-xmax", .95, .04, 4, (-5, 0), 10, .49),
    ("edge-ymin", -.06, -.96, 172, (2, 5), 15, .36),
    ("edge-ymax", .03, .96, -42, (-3, -4), 12, .47),
    ("central-A", -.27, -.15, 37, (5, -1), 17, .34),
    ("central-B", .27, .20, 114, (-2, 4), 11, .45),
]

def configure(env, degrees, xy):
    sampler = env.raw.placement_initializer.samplers["CollisionObjectSampler"]
    sampler.ensure_object_boundary_in_range = False
    sampler.x_range = (xy[0], xy[0])
    sampler.y_range = (xy[1], xy[1])
    sampler.rotation = (np.deg2rad(degrees), np.deg2rad(degrees))

def collect(index):
    name, fx, fy, yaw, side, height, speed = SLOTS[index]
    # Conservative planar bounding box from the physical holder dimensions.
    half = np.array([.081, .036])
    seed = 862500 + index
    path = ROOT / "checks" / f"collect-{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    alternate = ROOT/"alternate"/path.name
    if alternate.exists():
        data_name=f"seed-{seed}.npz"
        shutil.copyfile(alternate.parent/data_name,ROOT/"candidates"/data_name)
        shutil.copyfile(alternate,path)
        return json.loads(path.read_text())
    for attempt in range(40):
        # Keep each slot in its own zone. Explore alternate wrist/holder alignments.
        degree = (yaw + [0,0,12,-18,24,-31,42,-48][attempt%8]+180)%360-180
        ang = np.deg2rad(degree)
        c,s=abs(np.cos(ang)),abs(np.sin(ang))
        extent=np.array([[c,s],[s,c]]) @ half
        max_xy=np.array(TABLE_HALF[:2])-extent-.009
        scale=(1., .94, .87, .80, .74)[attempt//8]
        xy = max_xy * [fx, fy] * scale
        pad, offset = [(.010,.006),(.009,-.018),(.011,.014),(.010,-.006),(.012,.024),(.009,-.028)][(attempt+index)%6]
        route = dict(offset_xy_m=(np.asarray(side)/100).tolist(), clearance_m=height/100,
                     speed=speed, approach_steps=105 + (index % 3)*15)
        env = RobosuiteMultiRobotEnv({**ENV, "cameras":False})
        try:
            configure(env, degree, xy)
            result, data = single_demo(env, seed, pad, offset, route)
            expected = env.raw.bin1_pos[:2] + xy
            assert np.linalg.norm(data["holder_pose"][0,:2,3] - expected) < .0005
            angle = np.arctan2(data["holder_pose"][0,1,0],data["holder_pose"][0,0,0])
            assert abs(np.angle(np.exp(1j*(angle-ang)))) < .002
        finally:
            env.close()
        miss=float(np.linalg.norm(np.array(result["before_closing_target_m"])-result["before_closing_pad_m"]))
        print("collect", index+1, name, attempt+1, result["placed"],"held",result["after_closing_held"],"lifted",result["grasped_and_lifted"],"miss_cm",round(100*miss,1),flush=True)
        if result["placed"] and result["after_closing_held"] and result["after_lifting_held"]:
            close = int(np.flatnonzero(data["actions"][:,6]>0)[0])
            result.update(slot=name, seed=seed, yaw_deg=degree, xy_offset_m=xy.tolist(),
                          minimum_table_edge_clearance_m=float(min(np.asarray(TABLE_HALF[:2])-extent-np.abs(xy))),
                          route=route, pad_height_m=pad, grasp_offset_m=offset,
                          first_close_step_zero_based=close, attempts=attempt+1, inset_scale=scale)
            np.savez_compressed(ROOT/"candidates"/f"seed-{seed}.npz",**data)
            path.write_text(json.dumps(result,indent=2))
            return result
    raise RuntimeError(f"No verified grasp for {name}")

def replay(row):
    path=ROOT/"checks"/f"replay-{row['seed']}.json"
    if path.exists():
        return json.loads(path.read_text())
    batch.setup(ROOT, True)
    try:
        configure(batch.env,row["yaw_deg"],row["xy_offset_m"])
        report=batch.replay(row)
    finally:
        batch.env.close()
    path.write_text(json.dumps(report,indent=2))
    print("replayed",row["slot"],row["steps"],report["max_abs_state_diff"],flush=True)
    return report

def main():
    for subdir in ("dataset/sources","dataset/rgb","candidates","checks"):
        (ROOT/subdir).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        rows=list(pool.map(collect,range(len(SLOTS))))
    with ProcessPoolExecutor(2) as pool:
        rows=list(pool.map(replay,rows))
    dataset=ROOT/"dataset"
    mg=dataset/"mimicgen_sources.hdf5"
    if not mg.exists():
        assert prepare_source(dataset/"sources",mg)==10
    with h5py.File(mg, "r+") as merged:
        merged.attrs.update(source_type="scripted_simulator_expert",human_teleoperated=False,control_hz=20,task=ENV["task"])
        assert len(merged["data"])==10
        for i,row in enumerate(rows):
            name=f"seed-{row['seed']}"
            with h5py.File(dataset/"rgb"/(name+".h5")) as h, np.load(dataset/"sources"/(name+".npz")) as src:
                demo=merged[f"data/demo_{i}"]
                assert demo.attrs["source_file"]==name+".npz"
                np.testing.assert_array_equal(src["actions"],demo["actions"][:])
                if "states" not in demo:
                    demo.create_dataset("states",data=src["states"],compression="gzip")
                demo.attrs.update(seed=row["seed"],initial_position_world_m=row["object_start_m"],
                                  yaw_deg=row["yaw_deg"],xy_offset_m=row["xy_offset_m"],replay_lifted=True,replay_placed=True)
                for cam in ("agentview","robot0_eye_in_hand"):
                    assert h[cam].shape==(row["steps"],128,128,3)
                    assert h[cam][0].std()>1 and np.any(h[cam][0]!=h[cam][-1])
    manifest=dict(task=ENV["task"],robot="Panda",provenance="scripted",human_teleoperated=False,
                  objects_per_episode=1,control_hz=20,placement="explicit XY and yaw per seed, see run_wide10.configure; seed alone does not reproduce this reset",
                  total_steps=sum(r["steps"] for r in rows),episodes=rows)
    (dataset/"manifest.json").write_text(json.dumps(manifest,indent=2))
    with (dataset/"episodes.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["zone","seed","x_m","y_m","yaw_deg","steps","first_close_step","replay_lift","replay_place"])
        for r in rows:
            w.writerow([r["slot"],r["seed"],*r["object_start_m"][:2],r["yaw_deg"],r["steps"],r["first_close_step_zero_based"],r["replay_lift"],r["replay_place"]])
    print("COMPLETE",manifest["total_steps"],flush=True)

if __name__=="__main__":
    main()
