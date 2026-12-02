"""Rebuild the selected placements with an independent simulator for every rollout."""
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from collect_source import ENV, RobosuiteMultiRobotEnv, single_demo
import holder_source_set as batch
from generate import prepare_source


def canonical(job):
    out, row = job
    seed = row["seed"]
    for height, offset in [(.010,.006), (.009,-.018), (.011,.006), (.012,-.018)]:
        env = RobosuiteMultiRobotEnv({**ENV, "cameras": False})
        try:
            result, data = single_demo(env, seed, height, offset)
        finally:
            env.close()
        if result["placed"]:
            np.testing.assert_allclose(result["object_start_m"], row["object_start_m"], atol=1e-8)
            np.savez_compressed(out / "candidates" / f"seed-{seed}.npz", **data)
            return dict(**result, pad_height_m=height, grasp_offset_m=offset)
    return None


def render_and_verify(job):
    root, row = job
    batch.setup(root, True)
    try:
        result = batch.replay(row)
        (root/"checks"/f'{result["seed"]}.json').write_text(json.dumps(result))
        return result
    finally:
        batch.env.close()


def main(parent):
    root = parent / "fresh"
    for path in ["candidates", "checks", "dataset/rgb", "dataset/sources"]:
        (root/path).mkdir(parents=True, exist_ok=True)
    first = json.loads((parent/"selected.json").read_text())
    attempts = json.loads((parent/"attempts.json").read_text())
    available = [r for r in attempts if r["placed"] and r["seed"] not in {i["seed"] for i in first}]
    with ProcessPoolExecutor(4) as pool:
        chosen = []
        for r in pool.map(canonical, [(root, row) for row in first]):
            if r:
                chosen.append(r)
            print("canonical", None if r is None else (r["seed"], r["steps"]), flush=True)
        for row in available:
            if len(chosen) == 10:
                break
            r = pool.submit(canonical, (root,row)).result()
            if r:
                chosen.append(r)
    assert len(chosen) == 10
    chosen.sort(key=lambda r: r["seed"])
    (root / "selected.json").write_text(json.dumps(chosen, indent=2))
    with ProcessPoolExecutor(5) as pool:
        results = list(pool.map(render_and_verify, [(root, row) for row in chosen]))
    dataset = root / "dataset"
    assert prepare_source(dataset / "sources", dataset / "mimicgen_sources.hdf5") == 10
    import csv
    meta = dict(task=ENV["task"], robot="Panda", provenance="scripted", human_teleoperated=False,
                objects_per_episode=1, screening_attempts=len(attempts),
                screening_successes=sum(r["placed"] for r in attempts),
                sampling="seeded placements; select spatially separated successes, rebuild each independently",
                action_space="7D normalized OSC_POSE: delta position, delta rotation, gripper command",
                cameras="128x128 uint8 RGB, robosuite observable orientation, pre-action frames",
                episodes=results)
    (dataset / "manifest.json").write_text(json.dumps(meta, indent=2))
    with (dataset / "episodes.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["seed","start_x_m","start_y_m","start_z_m","steps","replay_lift","replay_place"])
        for r in results:
            w.writerow([r["seed"], *r["object_start_m"], r["steps"], r["replay_lift"], r["replay_place"]])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
