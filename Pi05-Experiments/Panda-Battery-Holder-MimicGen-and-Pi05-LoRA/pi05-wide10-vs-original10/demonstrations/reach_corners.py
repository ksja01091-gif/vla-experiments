"""Try an elevated approach and different wrist alignments within the same zones."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from run_wide10 import SLOTS, ROOT, TABLE_HALF, ENV, RobosuiteMultiRobotEnv, configure, single_demo

def try_zone(index):
    name,fx,fy,_,side,height,speed=SLOTS[index]
    seed=862500+index
    ref=ROOT/"checks"/f"collect-{seed}.json"
    alternate=ROOT/"alternate"
    if (alternate/f"collect-{seed}.json").exists():
        return
    yaws={0:[78,57,102,70,55,90],2:[83,66,49,105,78,95],
          6:[-109,62,89,48,107,-127],7:[-100,68,-122,91,55,77]}[index]
    for k in range(24):
        if ref.exists():
            return
        deg=yaws[k%6]
        a=np.deg2rad(deg); c,s=abs(np.cos(a)),abs(np.sin(a))
        extent=np.array([[c,s],[s,c]]) @ [.081,.036]
        scale=[.98,.90,.82,.74][k//6]
        xy=(np.asarray(TABLE_HALF[:2])-extent-.009)*[fx,fy]*scale
        route=dict(offset_xy_m=(np.asarray(side)*.008).tolist(),clearance_m=height/100,
                   speed=speed,approach_steps=145,staging_xyz_m=[.38,.27,1.015])
        pad,offset=[(.010,.006),(.009,-.018),(.011,.014),(.010,-.006),(.010,.006),(.009,-.018)][k%6]
        env=RobosuiteMultiRobotEnv({**ENV,"cameras":False})
        try:
            configure(env,deg,xy)
            r,data=single_demo(env,seed,pad,offset,route)
            np.testing.assert_allclose(data["holder_pose"][0,:2,3],env.raw.bin1_pos[:2]+xy,atol=.0005)
            rot=data["holder_pose"][0,:3,:3]
            assert abs(np.angle(np.exp(1j*(np.arctan2(rot[1,0],rot[0,0])-a))))<.002
        finally:
            env.close()
        print("alternate",index+1,k+1,deg,r["placed"],r["after_closing_held"],r["grasped_and_lifted"],flush=True)
        if r["placed"] and r["after_closing_held"] and r["after_lifting_held"]:
            r.update(slot=name,seed=seed,yaw_deg=deg,xy_offset_m=xy.tolist(),
                     minimum_table_edge_clearance_m=float(min(np.array(TABLE_HALF[:2])-extent-np.abs(xy))),
                     route=route,pad_height_m=pad,grasp_offset_m=offset,
                     first_close_step_zero_based=int(np.flatnonzero(data["actions"][:,6]>0)[0]),
                     alternate_attempt=k+1,inset_scale=scale)
            np.savez_compressed(alternate/f"seed-{seed}.npz",**data)
            (alternate/f"collect-{seed}.json").write_text(json.dumps(r,indent=2))
            return
if __name__=="__main__":
    (ROOT/"alternate").mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as p:
        list(p.map(try_zone,[0,2,6,7]))
