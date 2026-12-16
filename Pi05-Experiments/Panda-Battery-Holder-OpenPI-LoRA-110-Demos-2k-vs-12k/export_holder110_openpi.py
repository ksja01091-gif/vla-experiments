import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
from xenoarm.data.converters.xenoarm_sim import from_npz
from xenoarm.data.export import LeRobotWriter

HERE = Path.cwd()
scratch = Path((HERE/"scratch.path").read_text().strip())
spec = json.loads((HERE/"observations110/manifest.json").read_text())
repo_id = "xenoarm_holder_audit/panda_centered10_aug100"
data = Path(os.environ["HF_LEROBOT_HOME"])/repo_id
sys.path.insert(0,str(HERE.parent/"panda_holder_regrasp20_aug500_pi05_r32_50k_20261207"))
from rgb_store import decode

CAM_MAP = {"agentview_rgb":"agentview","wrist_rgb":"robot0_eye_in_hand"}
TEMP = scratch/"episode-exchange.npz"
def main():
    write=LeRobotWriter("openpi",repo_id,root=data,provenance=dict(
        task=spec["task"], source_split_sha256=spec["source_split_sha256"],
        source_count=10, augmented_count=100, pose="recomputed from saved arm joints in the original MuJoCo model"))
    for i,r in enumerate(spec["episodes"]):
        with np.load(r["derived_state"], allow_pickle=False) as z:
            data_npz=dict(z)
        with h5py.File(r["images"]) as f:
            for key,cam in CAM_MAP.items():
                if "rgb_lossless" in f:
                    data_npz[key]=decode(f["rgb_lossless"][cam],r["steps"])
                else:
                    data_npz[key]=f[cam][:]
        np.savez(TEMP,**data_npz)
        row=dict(seed=r["seed"],success=True,task_id="robosuite/pick_place_battery_holder_two_tables/panda")
        ep=from_npz(TEMP,meta={"source":r["origin"]},row=row,robot_name="panda",
                    assume_base_position=spec["robot_base_pos"],fps=spec["control_hz"])
        ep.meta["source_episode"]=f"seed-{r['seed']}"
        ep.meta["source_actions_sha256"]=r["source_action_sha256"]
        ep.meta["source_images_sha256"]=r["source_image_sha256"]
        write.add(ep)
        if (i+1)%5==0: print("OPENPI EPISODES",i+1,"/110",flush=True)
    write.close()
    TEMP.unlink(missing_ok=True)
    meta=json.loads((data/"meta/xenoarm_dataset.json").read_text())
    assert meta["episodes"]==110 and meta["frames"]==67727
    (HERE/"openpi_export_verified.json").write_text(json.dumps({**meta,"dataset_path":str(data)},indent=2))
    print("OPENPI EXPORT VERIFIED",meta["episodes"],meta["frames"],flush=True)
if __name__=="__main__": main()
