"""Summarize causal controls and original-rollout agreement in millimetres."""
from pathlib import Path
import json
import numpy as np


def rounded(x):
    return None if not np.isfinite(x) else round(float(x),3)


def summary(data,orig,baseline):
    held=data["held"].astype(bool)
    lift=np.flatnonzero(data["lift"])
    begin=int(lift[0]) if len(lift) else None
    ever_grasp=np.any(held)
    end=int(np.flatnonzero(held)[-1])+1 if ever_grasp else None
    earlier=orig["lifted_once"]
    orig_loss=int(np.flatnonzero(orig["held"])[-1])+1
    orig_lift=int(np.flatnonzero(earlier)[0])
    critical=slice(max(0,orig_lift-5), min(len(held),orig_loss+6))
    def describe(times):
        ix=np.asarray(times,dtype=int)
        if not len(ix):
            return {}
        def median(key):
            v=data[key][ix]
            return [rounded(np.median(col[np.isfinite(col)])) if np.isfinite(col).any() else None for col in v.T]
        return dict(samples=len(ix),depth_from_tip_mm=median("depth_mm"),side_clearance_mm=median("side_mm"),
                    normal_force_N=median("normal_N"),tangential_force_N=median("tangential_N"),
                    effective_mu=median("mu"),
                    touches_support=int(data["holder_support_contact"][ix].sum()))
    terminal=range(max(0,end-20),end) if end else []
    bilateral=held & (data["normal_N"].min(axis=1)>0.01)
    early=np.flatnonzero(bilateral & (np.arange(len(held))>=begin))[:10] if begin is not None else []
    last=np.array([t for t in terminal if bilateral[t]],int)
    loss=bool(begin is not None and end is not None and end+2<len(held) and
              np.any((~data["over"][end+2:]) & (data["xyz"][end+2:,2] < data["xyz"][end-1,2]-.02)))
    index=min(max(orig_loss+20,0),len(held)-1)
    result=dict(lift=begin,last_bilateral_plus_one=end,drop_outside=loss,
                held_over_goal=bool(np.any(held & data["lift"] & data["over"])),
                placed=bool(np.any(data["placed"])),held_at_orig_loss_plus20=bool(held[index]),
                lifted_bilateral_count=int(np.sum(held & data["lift"])),
                original_lift=orig_lift,original_loss=orig_loss,
                early=describe(early),pre_loss=describe(last),
                final_holder_xyz_m=data["xyz"][-1].round(5).tolist(),
                support_contacts_near_loss=(np.flatnonzero(data["holder_support_contact"] & (np.arange(len(held))>=orig_loss-5) & (np.arange(len(held))<=orig_loss+5))).tolist())
    if begin is not None and end and end>begin:
        result["holder_motion_in_finger_frame_mm"]=np.round((data["relative_holder_in_finger_frame_m"][end-1]-data["relative_holder_in_finger_frame_m"][begin])*1000,2).tolist()
    if baseline:
        for key,origkey in (("xyz","holder_xyz"),("pad","pad_midpoint_xyz")):
            error=1000*np.linalg.norm(data[key]-orig[origkey],axis=1)
            result[key+"_max_error_critical_mm"]=rounded(error[critical].max())
            result[key+"_max_error_before_loss_mm"]=rounded(error[:orig_loss+1].max())
        result["held_mismatches_before_loss"]=int((held[:orig_loss+1]!=orig["held"][:orig_loss+1]).sum())
        result["grip_cmd_max_error_before_loss"]=rounded(abs(data["actions"][:orig_loss+1,-1]-orig["gripper_command"][:orig_loss+1]).max())
    return result


if __name__=="__main__":
    import sys
    job,ref=map(Path,sys.argv[1:])
    all_rows={}
    for seed in (1,38,39):
        with np.load(ref/"diagnostics"/f"seed-{seed:02d}.npz") as orig:
            for variant in ("model","control","friction","depth","depth_friction"):
                path=job/f"{variant}-{seed}.npz"
                if path.exists():
                    with np.load(path) as f:
                        all_rows[f"{seed}/{variant}"]=summary(f,orig,variant=="model")
    (job/"contact_summary.json").write_text(json.dumps(all_rows,indent=2,allow_nan=False))
