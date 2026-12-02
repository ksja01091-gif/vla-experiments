"""Diagnose reproducibility with a fresh simulator per episode, without rendering."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from collect_source import ENV, RobosuiteMultiRobotEnv


def check(job):
    path, rec = job
    env = RobosuiteMultiRobotEnv({**ENV, "cameras": False})
    try:
        seed = rec["seed"]
        env.reset(seed)
        raw = env.raw
        with np.load(Path(path)/"candidates"/f"seed-{seed}.npz") as s:
            actions, states = s["actions"], s["states"]
        z = rec["object_start_m"][2]
        diff = 0
        streak, lifted = 0, False
        for t, a in enumerate(actions):
            delta = np.max(np.abs(raw.sim.get_state().flatten() - states[t]))
            if t == 0:
                initial = delta
            diff = max(diff, delta)
            env.step(a)
            held = raw._check_grasp(raw.robots[0].gripper, raw.objects[0])
            streak = streak + 1 if held and env.object_position("batteryholder")[2] >= z + .04 else 0
            lifted |= streak >= 3
        return dict(seed=seed, initial=float(initial), max_diff=float(diff), lifted=bool(lifted),
                    placed=bool(env.success({"kind":"native"})), end=env.object_position("batteryholder").tolist())
    finally:
        env.close()


if __name__ == "__main__":
    path = Path(sys.argv[1])
    records = json.loads((path/"selected.json").read_text())
    with ProcessPoolExecutor(3) as p:
        rows = []
        for row in p.map(check, [(path, r) for r in records]):
            print(json.dumps(row), flush=True)
            rows.append(row)
    (path/"fresh_replay.json").write_text(json.dumps(rows, indent=2))
