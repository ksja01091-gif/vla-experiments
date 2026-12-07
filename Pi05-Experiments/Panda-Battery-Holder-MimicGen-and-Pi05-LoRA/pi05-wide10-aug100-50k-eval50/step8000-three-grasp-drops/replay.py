"""Three original initial states, policy noise seeds, cameras and action conversion."""
import itertools
import json
import os
import sys
from multiprocessing import get_context
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
from physics import ContactProbe, new_env, run_physics


def trace_chunk(env, probe, actions):
    pads, objs, held = [], [], []
    for a in actions:
        env.step(a)
        pads.append(probe.mid())
        objs.append(probe.xyz())
        held.append(bool(probe.raw._check_grasp(probe.raw.robots[0].gripper,probe.obj)))
    return np.asarray(pads),np.asarray(objs),np.asarray(held)


def shadow(seed, pipe):
    """Probe batch-dependent candidates from an identical CPU physics boundary."""
    env,_ = new_env(seed)
    probe = ContactProbe(env)
    try:
        while True:
            cmd,*args = pipe.recv()
            if cmd == "end":
                break
            if cmd == "commit":
                trace_chunk(env,probe,args[0])
                continue
            # Copy-on-write fork is used only inside this headless CPU process.
            pid = os.fork()
            if pid == 0:
                try:
                    pipe.send(trace_chunk(env,probe,args[0]))
                finally:
                    os._exit(0)
            if os.waitpid(pid,0)[1]:
                raise RuntimeError("CPU shadow failed")
    finally:
        env.close()


def ask(addr,q,n,extra):
    with Client(addr,family="AF_UNIX") as client:
        client.send((q,n,extra))
        if not client.poll(240):
            raise TimeoutError("8k policy")
        return client.recv()


def model_rollout(seed, ref, folder, addr):
    ref_file = ref/"diagnostics"/f"seed-{seed:02d}.npz"
    with np.load(ref_file) as f:
        original = dict(f)
    env,obs = new_env(seed,True)
    probe = ContactProbe(env)
    ctx = get_context("spawn")
    pipe,child = ctx.Pipe()
    twin = ctx.Process(target=shadow,args=(seed,child))
    twin.start()
    child.close()
    pref = (1,0)
    commands,checks = [],[]
    follow = True
    bad = 0
    try:
        for t in range(0,800,10):
            q=dict(external=env.camera_image("agentview"),wrist=env.camera_image("robot0_eye_in_hand"),
                   state=np.r_[obs["robot0_joint_pos"],obs["robot0_gripper_qpos"]].astype("f4"),seed=seed,t=t)
            sl = slice(t,t+10)
            candidates = [pref] if not follow else list(dict.fromkeys([pref,(1,0),(2,0),(4,0),(8,0),(3,0),(5,0),(6,0),(7,0)] +
                       [(n,k) for k in (1,2,3,4) for n in (2,4,8)]))
            best = None
            seen = set()
            for n,extra in candidates:
                a = ask(addr,q,n,extra)
                key = a.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                pipe.send(("test",a))
                if not pipe.poll(60):
                    raise TimeoutError("physics lookahead")
                pads,xyz,h = pipe.recv()
                err=max(float(np.abs(pads-original["pad_midpoint_xyz"][sl]).max()),
                        float(np.abs(xyz-original["holder_xyz"][sl]).max()))
                gerr=float(np.abs(a[:,-1]-original["gripper_command"][sl]).max())
                hm=int(np.sum(h!=original["held"][sl]))
                score=err+0.001*gerr+0.0001*hm
                if best is None or score<best[0]:
                    best=(score,(n,extra),a,err,gerr,hm)
                if err<1e-8 and gerr<1e-6 and hm==0:
                    break
            score,pref,actions,err,gerr,hm=best
            bad = bad+1 if err>0.001 else 0
            if bad>=2:
                follow=False
                pref=(1,0)
            pipe.send(("commit",actions))
            checks.append(dict(t=t,context=best[1],candidates=len(seen),pose_error_m=err,grip_error=gerr,held_mismatch=hm))
            for a in actions:
                env.step(a)
                obs=env.observe()
                probe.observe()
                commands.append(a.copy())
            if t%100==0:
                print("8k",seed,t,"max xyz discrepancy in chunk (mm)",round(err*1000,4),flush=True)
        data=probe.arrays()
        data["actions"]=np.stack(commands)
        np.savez_compressed(folder/f"model-{seed}.npz",**data)
        (folder/f"alignment-{seed}.json").write_text(json.dumps(checks,indent=2))
    finally:
        pipe.send(("end",))
        twin.join(30)
        pipe.close()
        env.close()


if __name__=="__main__":
    _,mode,seed,ref,*tail=sys.argv
    folder=Path.cwd()
    if mode=="model":
        model_rollout(int(seed),Path(ref),folder,tail[0])
    else:
        with np.load(folder/f"model-{seed}.npz") as file:
            base=dict(file)
        for variant in ("control","friction","depth","depth_friction"):
            run_physics(int(seed),base,folder,variant)
            print(seed,variant,"complete",flush=True)
