import json
import numpy as np
from collect20 import ROOT, ENV, RobosuiteMultiRobotEnv, configure

for path in sorted((ROOT/"checks").glob("source-[0-9]*.json")):
    row=json.loads(path.read_text())
    env=RobosuiteMultiRobotEnv({**ENV,"cameras":False})
    try:
        configure(env,row["yaw_deg"],row["xy_offset_m"])
        env.reset(row["seed"])
        with np.load(ROOT/"candidates"/f"seed-{row['seed']}.npz") as h:
            diff=env.raw.sim.get_state().flatten()-h["states"][0]
        print(row["seed"],row["attempts"],"initial_max_abs",max(abs(diff)),flush=True)
    finally:
        env.close()
