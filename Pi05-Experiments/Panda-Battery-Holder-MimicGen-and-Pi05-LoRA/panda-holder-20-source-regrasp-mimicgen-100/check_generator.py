"""Preflight the same official generation settings on an already verified source."""
from augment100 import initialize, layout, correction
from collect20 import OLD, ROOT, configure, save
import json
import numpy as np
import generate as mg


if __name__=="__main__":
    template=json.loads((OLD/"manifest.json").read_text())["episodes"][0]
    seed=9400000
    yaw,xy=layout(template,seed,1.)
    spec=mg.MG_TaskSpec()
    spec.add_subtask(object_ref="holder",subtask_term_signal="lift",subtask_term_offset_range=(0,0),
                     selection_strategy="random",num_interpolation_steps=8)
    spec.add_subtask(object_ref="table",subtask_term_signal=None,selection_strategy="random",num_interpolation_steps=16)
    gen=mg.DataGenerator(spec,str(OLD/"mimicgen_sources.hdf5"),demo_keys=["demo_0"])
    initialize(seed)
    sim=mg.Simulation()
    try:
        configure(sim.env,yaw,xy)
        sim.seed=seed
        out=gen.generate(env=sim,env_interface=mg.BatteryInterface(sim),select_src_per_subtask=False,
                         transform_first_robot_pose=False,interpolate_from_last_target_pose=True)
        err=float(np.linalg.norm(np.array(sim.source_position[:2])-sim.env.raw.bin1_pos[:2]-xy))
        save(ROOT/"preflight.json",dict(seed=seed,start_xy_error_m=err,success=bool(sim.is_success()["task"]),
                                        gripper_changes=correction(np.asarray(out["actions"]))))
    finally:
        sim.env.close()
