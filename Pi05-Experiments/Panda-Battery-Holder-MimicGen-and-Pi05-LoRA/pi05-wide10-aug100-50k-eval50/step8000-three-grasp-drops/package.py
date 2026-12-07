"""Package matched physics measurements and trace alignment for the three requested seeds."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import numpy as np
from summarize import summary

def main(job, ref):
    records = {}
    flat=[]
    with ZipFile(job/"three_seed_contact_traces.zip","w",compression=ZIP_DEFLATED) as archive:
        for seed in (1,38,39):
            folder=job if seed==1 else job/"recovery"
            original_path=ref/"diagnostics"/f"seed-{seed:02d}.npz"
            archive.write(original_path,"original/"+original_path.name)
            archive.write(folder/f"alignment-{seed}.json",f"matched/seed-{seed:02d}/alignment.json")
            with np.load(original_path) as original:
                for variant in ("model","control","depth","friction","depth_friction"):
                    path=folder/f"{variant}-{seed}.npz"
                    archive.write(path,"matched/"+path.name)
                    with np.load(path) as f:
                        z=summary(f,original,variant=="model")
                        z["holding_at_horizon"]=bool(f["held"][-1])
                        lift=z["lift"]
                        if lift is not None:
                            until=(z["last_bilateral_plus_one"] or len(f["held"]))-1
                            rot=f["holder_orientation"]
                            relative=rot[lift].T@rot[until]
                            z["holder_rotated_deg_from_lift_to_last_contact"]=round(float(np.rad2deg(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1)))),1)
                        records[f"{seed:02d}/{variant}"]=z
                        flat.append(dict(seed=seed,condition=variant,lift_step=lift,
                            first_step_after_last_bilateral=z["last_bilateral_plus_one"] if not z["holding_at_horizon"] else None,
                            holding_at_step_799=z["holding_at_horizon"],held_over_target=z["held_over_goal"],final_task_registered=z["placed"],
                            depth_early_left_mm=z["early"].get("depth_from_tip_mm",[None,None])[0],
                            depth_early_right_mm=z["early"].get("depth_from_tip_mm",[None,None])[1],
                            pre_loss_depth_left_mm=z["pre_loss"].get("depth_from_tip_mm",[None,None])[0],
                            pre_loss_depth_right_mm=z["pre_loss"].get("depth_from_tip_mm",[None,None])[1],
                            pre_loss_side_left_mm=z["pre_loss"].get("side_clearance_mm",[None,None])[0],
                            pre_loss_side_right_mm=z["pre_loss"].get("side_clearance_mm",[None,None])[1]))
        (job/"matched_contact_summary.json").write_text(json.dumps(records,indent=2,allow_nan=False))
        with (job/"matched_contact_table.csv").open("w",newline="") as f:
            out=csv.DictWriter(f,fieldnames=flat[0].keys()); out.writeheader(); out.writerows(flat)
        for f in ("physics.py","summarize.py","package.py","recovery/replay.py","recovery/diagnostic_policy.py","matched_contact_summary.json","matched_contact_table.csv"):
            archive.write(job/f,f)
        archive.write(ref/"pi05_10_eval.py","original/pi05_10_eval.py")
        archive.write(ref/"pi05_10_policy.py","original/pi05_10_policy.py")
        archive.write(ref/"train_stats.json","original/train_stats.json")

if __name__=="__main__":
    import sys
    main(*map(Path,sys.argv[1:]))
