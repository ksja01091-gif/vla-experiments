"""Preserve the wide ten sources and collect ten additional physical recoveries."""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from recovery_motion import ENV, RobosuiteMultiRobotEnv, single_demo
from run_wide10 import TABLE_HALF, configure
import holder_source_set as batch
import generate as mg

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "panda_holder_wide10_20261205_v1" / "dataset"
DATA = ROOT / "dataset"


def save(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def collect(i):
    old = json.loads((OLD/"manifest.json").read_text())["episodes"][i]
    seed = 872610 + i
    report = ROOT/"checks"/f"source-{seed}.json"
    if report.exists():
        previous=json.loads(report.read_text())
        if previous.get("fresh_scene_per_attempt") or (ROOT/"checks"/f"source-replay-{seed}.json").exists():
            return previous
    for k in range(42):
        env = RobosuiteMultiRobotEnv({**ENV, "cameras":False})
        try:
            rng = np.random.default_rng(seed + 100*k)
            yaw = old["yaw_deg"] + rng.uniform(-5,5)
            rad = np.deg2rad(yaw)
            c,s = abs(np.cos(rad)),abs(np.sin(rad))
            extent = np.array([[c,s],[s,c]])@[.081,.036]
            bound = np.array(TABLE_HALF[:2])-extent-.010
            xy = np.clip(np.array(old["xy_offset_m"])*max(.46,.87-.025*k) + rng.uniform(-.012,.012,2), -bound,bound)
            configure(env,yaw,xy)
            route = dict(old["route"])
            angle = (i*137.5 + k*65)*np.pi/180
            radius = rng.uniform(.035,.057)
            route.update(error_local_m=[radius*np.cos(angle),radius*np.sin(angle),rng.uniform(.016,.034)],
                         attempt_steps=int(rng.integers(46,85)),miss_close_steps=int(rng.integers(18,37)))
            row, trace = single_demo(env, seed, old["pad_height_m"], old["grasp_offset_m"], route)
            keep = (row["placed"] and row["after_closing_held"] and row["after_lifting_held"] and
                    not row["miss_held_at_end"] and row["correction_xy_m"] >= .023)
            print("SOURCE",i,k+1,"accepted",keep,"correction_cm",round(100*row["correction_xy_m"],1),flush=True)
            if keep:
                row.update(fresh_scene_per_attempt=True,yaw_deg=yaw,xy_offset_m=xy.tolist(),route=route,slot=old["slot"],
                           recovery=True,attempts=k+1,pad_height_m=old["pad_height_m"],grasp_offset_m=old["grasp_offset_m"])
                np.savez_compressed(ROOT/"candidates"/f"seed-{seed}.npz",**trace)
                save(report,row)
                return row
        finally:
            env.close()
    raise RuntimeError(f"No successful source in slot {i}")


def replay(row):
    report = ROOT/"checks"/f"source-replay-{row['seed']}.json"
    if report.exists():
        return json.loads(report.read_text())
    batch.setup(ROOT, True)
    try:
        configure(batch.env,row["yaw_deg"],row["xy_offset_m"])
        row=batch.replay(row)
    finally:
        batch.env.close()
    save(report,row)
    print("SOURCE_REPLAY",row["seed"],row["replay_place"],flush=True)
    return row


def main():
    for p in (ROOT/"candidates",ROOT/"checks",DATA/"sources",DATA/"rgb"):
        p.mkdir(parents=True,exist_ok=True)
    old = json.loads((OLD/"manifest.json").read_text())["episodes"]
    assert len(old)==10 and hashlib.sha256((OLD/"mimicgen_sources.hdf5").read_bytes()).hexdigest()=="91f389cde5da5cdb1cee132751790171875e63dc79ed913c96d3062a0f45959f"
    for row in old:
        assert row["replay_lift"] and row["replay_place"]
        for folder,ext in (("sources","npz"),("rgb","h5")):
            rel = Path(folder)/f"seed-{row['seed']}.{ext}"
            if not (DATA/rel).exists():
                os.link(OLD/rel,DATA/rel)
    with ProcessPoolExecutor(5) as pool:
        new=list(pool.map(collect,range(10)))
    with ProcessPoolExecutor(4) as pool:
        new=list(pool.map(replay,new))
    rows=[dict(row,recovery=False) for row in old]+new
    out=DATA/"mimicgen_sources.hdf5"
    if not out.exists():
        tmp=out.with_suffix(".building")
        tmp.unlink(missing_ok=True)
        assert mg.prepare_source(DATA/"sources",tmp)==20
        with h5py.File(tmp,"r+") as h:
            h.attrs.update(human_teleoperated=False,provenance="scripted MuJoCo",control_hz=20)
            for i,row in enumerate(rows):
                g=h[f"data/demo_{i}"]
                assert g.attrs["source_file"]==f"seed-{row['seed']}.npz"
                g.attrs.update(seed=row["seed"],recovery=row["recovery"],yaw_deg=row["yaw_deg"],replay_placed=True)
        tmp.replace(out)
    save(DATA/"manifest.json",dict(source_count=20,control_hz=20,episodes=rows))
    print("SOURCE_COMPLETE",20,flush=True)


if __name__=="__main__":
    main()
