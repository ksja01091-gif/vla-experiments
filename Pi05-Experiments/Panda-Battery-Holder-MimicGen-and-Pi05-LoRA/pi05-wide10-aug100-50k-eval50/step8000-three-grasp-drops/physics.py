"""Paired MuJoCo replays of three recorded 8k drops. No training or gradients."""
from pathlib import Path
import json
import numpy as np
import mujoco
from xenoarm.envs.robosuite_multi import RobosuiteMultiRobotEnv


def new_env(seed, cameras=False):
    env = RobosuiteMultiRobotEnv(dict(robot="panda", task="pick_place_battery_holder_two_tables",
                                      resolution=128, cameras=cameras))
    obs = env.reset(seed)
    return env, obs


class ContactProbe:
    def __init__(self, env):
        self.env = env
        self.raw = env.raw
        self.m = self.raw.sim.model
        self.d = self.raw.sim.data
        self.obj = self.raw.objects[0]
        self.ids = set(self.raw.obj_geom_id[self.obj.name])
        groups = self.raw.robots[0].gripper.important_geoms
        self.pads = [self.m.geom_name2id(groups[s+"_fingerpad"][0]) for s in ("left","right")]
        self.fingers = sorted({self.m.geom_name2id(n) for s in ("left","right") for n in groups[s+"_finger"]})
        self.is_object = np.zeros(self.m.ngeom, dtype=bool)
        self.is_object[list(self.ids)] = True
        self.is_finger = np.zeros(self.m.ngeom, dtype=bool)
        self.is_finger[self.fingers] = True
        self.is_support = np.array([any(word in (self.m.geom_id2name(i) or "") for word in ("table","floor"))
                                    for i in range(self.m.ngeom)])
        self.original_mu = self.m.geom_friction[self.fingers,0].copy()
        self.start = self.xyz()
        self.body_id = self.m.body_name2id(self.obj.root_body)
        self.streak = 0
        self.everlift = False
        self.goal = self.raw.right_table_top()[:2].copy()
        self.goal_half = self.m.geom_size[self.raw._right_table_id,:2].copy()
        self.records = []

    def xyz(self):
        return self.env.object_position("batteryholder").copy()

    def mid(self):
        return self.d.geom_xpos[self.pads].mean(0)

    def axis(self):
        return self.d.geom_xmat[self.pads[0]].reshape(3,3)[:,2].copy()

    def set_friction(self, factor):
        self.m.geom_friction[self.fingers,0] = factor*self.original_mu

    def observe(self):
        xyz=self.xyz()
        held=bool(self.raw._check_grasp(self.raw.robots[0].gripper,self.obj))
        self.streak=self.streak+1 if held and xyz[2]-self.start[2]>=0.04 else 0
        self.everlift |= self.streak>=3
        # Per pad: sum of normal forces, force-weighted contact depth from distal
        # edge and lateral edge clearance (mm), tangential force and effective mu.
        force=np.zeros(2)
        depth=np.zeros(2)
        side=np.zeros(2)
        shear=np.zeros(2)
        mus=np.zeros(2)
        contacts=self.d._data.contact
        first,second=contacts.geom1,contacts.geom2
        obj1,obj2=self.is_object[first],self.is_object[second]
        f1,f2=self.is_finger[first],self.is_finger[second]
        other=bool(np.any((f1 & ~obj2 & ~f2) | (f2 & ~obj1 & ~f1)))
        supported=bool(np.any((obj1 & self.is_support[second]) | (obj2 & self.is_support[first])))
        for i in np.flatnonzero((obj1 & f2) | (obj2 & f1)):
            c=contacts[int(i)]
            a,b=int(c.geom1),int(c.geom2)
            if a in self.ids and b in self.pads:
                pad=b
            elif b in self.ids and a in self.pads:
                pad=a
            else:
                continue
            wrench=np.zeros(6)
            mujoco.mj_contactForce(self.m._model,self.d._data,i,wrench)
            k=self.pads.index(pad)
            w=max(0.,wrench[0])
            local=self.d.geom_xmat[pad].reshape(3,3).T @ (c.pos-self.d.geom_xpos[pad])
            force[k]+=w
            depth[k]+=w*(self.m.geom_size[pad,2]-local[2])*1000.
            side[k]+=w*(self.m.geom_size[pad,0]-abs(local[0]))*1000.
            shear[k]+=np.linalg.norm(wrench[1:3])
            mus[k]+=w*c.friction[0]
        denom=np.where(force>1e-6,force,np.nan)
        row=dict(xyz=xyz,pad=self.mid(),axis=self.axis(),held=held,lift=self.everlift,
                 over=bool(np.all(np.abs(xyz[:2]-self.goal)<=self.goal_half)),
                 placed=bool(self.everlift and self.env.success({"kind":"native"})),
                 depth_mm=depth/denom,side_mm=side/denom,normal_N=force,
                 tangential_N=shear,mu=mus/denom,other_finger_contact=other,
                 holder_support_contact=supported,
                 relative_holder_in_finger_frame_m=self.d.geom_xmat[self.pads[0]].reshape(3,3).T @ (xyz-self.mid()),
                 holder_orientation=self.d.body_xmat[self.body_id].reshape(3,3).copy())
        self.records.append(row)
        return row

    def arrays(self):
        return {k:np.stack([r[k] for r in self.records]) for k in self.records[0]}


def run_physics(seed, base, folder, variant):
    env,_=new_env(seed)
    try:
        probe=ContactProbe(env)
        with np.load(folder/f"model-{seed}.npz") as f:
            actions=f["actions"]
        h=base["held"]
        stable=next((t for t in range(len(h)-2) if h[t:t+3].all()),None)
        lift=np.flatnonzero(base["lift"])
        t_lift=int(lift[0]) if len(lift) else len(actions)
        for t,command in enumerate(actions):
            a=command.copy()
            if "friction" in variant and t==t_lift+1:
                probe.set_friction(2.)
            if "depth" in variant and stable is not None and max(1,stable-20)<=t<=t_lift:
                u=base["axis"][t-1]
                ramp=min(1.,(t-max(1,stable-20)+1)/10.)
                error=0.004*ramp-(probe.mid()-base["pad"][t-1]) @ u
                a[:3]=np.clip(a[:3]+u*np.clip(0.5*error/0.05,-0.08,0.08),-1,1)
            env.step(a)
            probe.observe()
        out=probe.arrays()
        if variant=="control":
            # Verify physics-only replay has exactly the model rollout dynamics.
            np.testing.assert_allclose(out["xyz"],base["xyz"],atol=1e-6,rtol=0)
            np.testing.assert_array_equal(out["held"],base["held"])
        np.savez_compressed(folder/f"{variant}-{seed}.npz",**out)
    finally:
        env.close()
