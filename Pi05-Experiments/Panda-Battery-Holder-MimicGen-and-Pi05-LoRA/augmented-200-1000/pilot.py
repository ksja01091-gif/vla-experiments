"""Matched MimicGen generation trials. Saves an auditable result per seed/method."""
import hashlib
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import generate as mg

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ["HOLDER_SOURCE"])
METHODS = ("same", "reselect")
PILOT = ROOT / "pilot_matched"
WORKERS = int(os.environ.get("HOLDER_WORKERS", "4"))


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temp.replace(path)


class TracedSimulation(mg.Simulation):
    def reset(self):
        super().reset()
        raw = self.env.raw
        self.initial = self.get_state()["states"]
        rotation = raw.sim.data.get_body_xmat(self.holder.root_body).reshape(3, 3)
        self.yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        self.trace = []
        self.grasped = False
        self.lift_step = None

    def step(self, action):
        super().step(action)
        raw = self.env.raw
        self.grasped |= bool(raw._check_grasp(raw.robots[0].gripper, self.holder))
        self.trace.append(raw.sim.data.get_site_xpos(raw.robots[0].gripper.important_sites["grip_site"]).copy())
        if self.lifted and self.lift_step is None:
            self.lift_step = len(self.trace)


def initialize():
    mg.Simulation = TracedSimulation
    mg.setup_worker(SOURCE, 10)
    mg.simulator.env.close()


def seed_constructor(seed):
    np.random.seed(seed)
    random.seed(seed)


def trial(seed, method):
    seed_constructor(seed)
    sim = TracedSimulation()
    try:
        return run_trial(sim, seed, method)
    finally:
        sim.env.close()


def run_trial(sim, seed, method):
    sim.seed = seed
    random.seed(seed + 400000)
    start_time = time.monotonic()
    generated = mg.generator.generate(
        env=sim, env_interface=mg.BatteryInterface(sim), select_src_per_subtask=(method == "reselect"),
        transform_first_robot_pose=False, interpolate_from_last_target_pose=True,
    )
    positions = np.asarray(sim.trace)
    split = sim.lift_step or len(positions)
    # Compare paths at equivalent phases, independent of episode duration.
    pick = np.linspace(0, split - 1, 20).astype(int)
    move = np.linspace(split - 1, len(positions) - 1, 20).astype(int)
    indices = np.asarray(generated["src_demo_inds"]).reshape(-1).tolist()
    assert len(indices) == 2
    assert method != "same" or indices[0] == indices[1]
    row = dict(seed=seed, method=method, indices=indices, start=sim.source_position.tolist(),
               yaw=sim.yaw, initial_hash=hashlib.sha256(sim.initial.tobytes()).hexdigest(),
               grasped=sim.grasped, lifted=bool(sim.lifted),
               success=bool(generated["success"] and sim.is_success()["task"]),
               path=positions[np.r_[pick, move]].tolist(), steps=len(positions),
               seconds=round(time.monotonic()-start_time, 2))
    return row, np.asarray(generated["actions"]), sim.initial, sim.env.object_position("batteryholder").copy()


def pilot_pair(seed):
    rows = []
    for method in METHODS:
        file = PILOT / f"{seed}-{method}.json"
        if not file.exists():
            row, _, _, _ = trial(seed, method)
            write_json(file, row)
        rows.append(json.loads(file.read_text()))
    assert rows[0]["initial_hash"] == rows[1]["initial_hash"], f"unmatched initial state {seed}"
    return rows


def main():
    PILOT.mkdir(exist_ok=True)
    expected = "e2a05fdd560a11b74ba83973cdc2fc108fc7aff14ffb6937a3071a33ddff8ee1"
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == expected
    pairs = []
    with ProcessPoolExecutor(WORKERS, initializer=initialize) as pool:
        for pair in pool.map(pilot_pair, range(61000, 61050)):
            pairs.append(pair)
            print("PILOT", len(pairs), "/50", pair[0]["seed"], {r["method"]:r["success"] for r in pair}, flush=True)
    counts = {m:sum(pair[i]["success"] for pair in pairs) for i,m in enumerate(METHODS)}
    exclusive = {m:sum(pair[i]["success"] and not pair[1-i]["success"] for pair in pairs)
                 for i,m in enumerate(METHODS)}
    path_cm = [float(np.linalg.norm(np.array(a["path"])-np.array(b["path"]), axis=1).mean()*100)
               for a,b in pairs if a["success"] and b["success"]]
    recombined = sum(b["success"] and b["indices"][0] != b["indices"][1] for a,b in pairs)
    if not max(counts.values()):
        raise RuntimeError("Both methods failed all 50 placements; inspect before mass generation.")
    # Close counts plus complementary successes or distinct successful paths justify retaining both.
    # Five counts / 50 and 1 cm are practical decision thresholds, not significance tests.
    complementary = min(exclusive.values()) > 0 or (path_cm and np.median(path_cm) >= 1)
    mixed = abs(counts["same"] - counts["reselect"]) <= 5 and recombined > 0 and complementary
    chosen = "mixed" if mixed else max(METHODS, key=counts.get)
    summary = dict(n=50, successes=counts, exclusive=exclusive, successful_distinct_sources=recombined,
                   median_paired_path_difference_cm=float(np.median(path_cm)) if path_cm else None,
                   selected=chosen)
    write_json(ROOT / "pilot_results.json", summary)
    print("PILOT RESULT", summary, flush=True)


if __name__ == "__main__":
    main()
