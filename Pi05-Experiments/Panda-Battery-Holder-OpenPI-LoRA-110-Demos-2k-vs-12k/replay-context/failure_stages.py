"""Passive measurements. Distances are in metres; no measurement reaches the policy."""
import os
from pathlib import Path

import numpy as np


class HolderTrace:
    def __init__(self, raw):
        self.raw = raw
        model = raw.sim.model
        self.obj = raw.objects[0]
        self.geom = np.array(sorted(raw.obj_geom_id[self.obj.name]), dtype=int)
        self.sizes = model.geom_size[self.geom].copy()
        kinds = model.geom_type[self.geom]
        # MuJoCo mjGEOM_CYLINDER = 5, mjGEOM_BOX = 6 in this holder definition.
        assert np.all(np.isin(kinds, [5, 6]))
        self.cyl = kinds == 5
        pads = raw.robots[0].gripper.important_geoms
        self.pads = [model.geom_name2id(p) for p in pads["left_fingerpad"] + pads["right_fingerpad"]]
        self.center = raw.right_table_top()[:2].copy()
        self.half = model.geom_size[raw._right_table_id, :2].copy()
        self.points = []

    def observe(self, pos, held, lifted, action):
        data = self.raw.sim.data
        pad = data.geom_xpos[self.pads].mean(0)
        rot = data.geom_xmat[self.geom].reshape(-1,3,3)
        local = np.einsum("ni,nij->nj", pad - data.geom_xpos[self.geom], rot)
        outside = np.maximum(np.abs(local) - self.sizes, 0.0)
        distances = np.linalg.norm(outside, axis=1)
        if self.cyl.any():
            p, dim = local[self.cyl], self.sizes[self.cyl]
            radial = np.maximum(np.linalg.norm(p[:,:2],axis=1)-dim[:,0], 0)
            axial = np.maximum(np.abs(p[:,2])-dim[:,1], 0)
            distances[self.cyl] = np.hypot(radial, axial)
        over = bool(np.all(np.abs(pos[:2]-self.center) <= self.half))
        self.points.append([*pos, *pad, distances.min(), held, lifted, over, action[-1]])

    def finish(self, seed, success, folder):
        points = np.asarray(self.points)
        result = classify(points, success)
        path = Path(folder)/"diagnostics"/f"seed-{seed:02d}.npz"
        path.parent.mkdir(exist_ok=True)
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as out:
            np.savez_compressed(out, holder_xyz=points[:,:3], pad_midpoint_xyz=points[:,3:6],
                                surface_distance_m=points[:,6], held=points[:,7].astype(bool),
                                lifted_once=points[:,8].astype(bool), over_goal=points[:,9].astype(bool),
                                gripper_command=points[:,10])
        os.replace(temp,path)
        return dict(**result, trace=f"diagnostics/{path.name}")


def classify(p, success):
    pos, dist = p[:,:3], p[:,6]
    held, lifted, over = p[:,7:10].astype(bool).T
    near = dist <= .02
    # Look past the last grasp so a recovered slip is not called a terminal drop.
    lift_held = held & lifted
    goal_reached_held = bool(np.any(lift_held & over))
    dropped = False
    carried = bool(np.any(lift_held & (np.linalg.norm(pos[:,:2]-pos[0,:2],axis=1) >= .02)))
    if np.any(lift_held):
        last = int(np.flatnonzero(held)[-1])
        after = np.arange(last+1, len(p))
        if len(after) >= 3 and not over[last]:
            dropped = bool(np.any((~over[after[2:]]) & (pos[after[2:],2] <= pos[last,2] - .02)))
    if success:
        stage = "success"
    elif not held.any():
        stage = "grasp_failure" if near.any() else "approach_failure"
    elif not lifted.any():
        stage = "lift_failure"
    elif dropped:
        stage = "transport_drop" if carried else "drop_after_lift"
    elif goal_reached_held:
        stage = "placement_failure"
    else:
        stage = "transport_incomplete"
    return dict(stage=stage, min_pad_surface_distance_m=float(dist.min()),
                approached_within_2cm=bool(near.any()), ever_above_goal_while_held=goal_reached_held,
                carried_2cm_while_held=carried, lost_grasp_and_fell_outside=dropped)
