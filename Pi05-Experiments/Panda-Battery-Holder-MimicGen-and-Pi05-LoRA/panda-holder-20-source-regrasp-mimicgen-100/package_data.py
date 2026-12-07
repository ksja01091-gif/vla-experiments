"""Index original and generated episodes without duplicating camera bytes.

For action-chunk training sample only targets inside the inclusive-exclusive
train_span in each episode; any padded future targets must also be masked.
"""
import json
from pathlib import Path

import h5py
import numpy as np
from augment100 import correction, far_from_test
from collect20 import ROOT, DATA, save
from xenoarm.envs.robosuite_multi import CAMERAS


def make_index():
    src=json.loads((DATA/"manifest.json").read_text())["episodes"]
    run=json.loads((ROOT/"dataset100.json").read_text())
    rows=[]
    for generated,episodes in [(False,src),(True,run["verified_episodes"])]:
        for r in episodes:
            seed=r["seed"]
            recovery=r["recovery"]
            if generated:
                obs_file=action_file=r["file"]
                obgroup="observations/"
                with h5py.File(ROOT/obs_file) as h:
                    actions=h["actions"][:]
                    assert h.attrs["replay_lifted"] and h.attrs["replay_placed"]
                    mask=h["bc_target_mask"][:]
                pos,yaw=r["start"],r["yaw_deg"]
            else:
                obs_file=f"dataset/rgb/seed-{seed}.h5"
                action_file=f"dataset/sources/seed-{seed}.npz"
                obgroup=""
                assert r["replay_lift"] and r["replay_place"]
                with np.load(ROOT/action_file) as h:
                    actions=h["actions"]
                mask=None
                pos,yaw=r["object_start_m"],r["yaw_deg"]
            changes=correction(actions)
            assert len(changes)==(4 if recovery else 2) and np.isfinite(actions).all() and np.abs(actions).max() <= 1.0001
            assert actions[0,6]<0 and actions[-1,6]<0 and actions.shape==(r["steps"],7)
            assert far_from_test(pos,yaw),f"evaluation pose overlap at {seed}"
            begin=changes[1] if recovery else 0
            end=len(actions)
            if mask is not None:
                assert np.array_equal(mask,np.arange(end)>=begin)
            with h5py.File(ROOT/obs_file) as h:
                obs=h[obgroup.rstrip("/")] if obgroup else h
                for key,dim in (("joint_pos",7),("gripper_qpos",2)):
                    assert obs[key].shape==(end,dim) and np.isfinite(obs[key][:]).all()
                for cam in CAMERAS:
                    assert obs[cam].shape==(end,128,128,3) and obs[cam].dtype==np.uint8
                    assert all(obs[cam][t].std()>1 for t in (0,begin,end//2,end-1))
            rows.append(dict(seed=seed,source_seed=r.get("source_seed",seed),generated=generated,recovery=recovery,
                             world_xyz=pos,yaw_deg=yaw,steps=end,actions_file=action_file,observation_file=obs_file,
                             observation_prefix=obgroup,gripper_changes=changes,train_span=[begin,end]))
    assert len(rows)==120 and len({r["seed"] for r in rows})==120
    keys=[tuple(np.round([*r["world_xyz"][:2],r["yaw_deg"]],6)) for r in rows]
    assert len(set(keys))==120
    all_attempts=[json.loads(p.read_text()) for p in (ROOT/"attempts").glob("*.json")]
    delta=np.array([r["correction_xy_m"] for r in run["verified_episodes"] if r["recovery"]])*100
    report=dict(source_count=len(src),generated_count=100,total_episodes=len(rows),
                source_new_recovery=sum(r["recovery"] for r in src),source_new_attempts=sum(r["attempts"] for r in src if r["recovery"]),
                augmented_recovery=len(delta),augmented_per_source=5,attempts=len(all_attempts),
                generation_native_success=sum(r["generation_success"] for r in all_attempts),
                accepted_and_replayed=100,heldout_pose_matches=0,heldout_pose_count=50,
                pose_exclusion="within 1 mm AND 1 degree of an evaluation initial holder pose",
                augmented_correction_cm_min_median_max=[float(x) for x in [min(delta),np.median(delta),max(delta)]],
                augmented_gripper_first_close_step_distinct=len({r["changes"][0] for r in run["verified_episodes"]}),
                total_pre_action_frames=sum(r["steps"] for r in rows),
                eligible_target_frames=sum(r["steps"]-r["train_span"][0] for r in rows),
                cameras=list(CAMERAS),control_hz=20,human_teleoperated=False)
    save(ROOT/"training_index.json",dict(format="indexed aligned RGB, robot state and actions",
         train_span="[start, end) excluding the scripted miss on recovery episodes",
         instruction=run["verified_episodes"][0]["instruction"],episodes=rows))
    save(ROOT/"quality_report.json",report)
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=="__main__":
    make_index()
