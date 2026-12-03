"""Record matched task outcomes, pose overlap, video provenance and generation yield."""
import argparse
import fcntl
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "assessment"


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def geometries(eval_pose, training):
    xy = np.asarray([p["xyz"][:2] for p in training])
    distances = np.linalg.norm(xy - eval_pose["xyz"][:2], axis=1)
    angle = np.array([p["yaw"] for p in training]) - eval_pose["yaw"]
    angles = np.abs(np.arctan2(np.sin(angle), np.cos(angle)))
    return dict(new_xy_and_new_yaw=bool(distances.min() > 1e-6 and angles.min() > 1e-6),
                no_close_training_layout=not bool(np.any((distances <= .01) & (angles <= np.deg2rad(5)))),
                nearest_xy_m=float(distances.min()), nearest_yaw_deg=float(np.rad2deg(angles.min())))


def conditions():
    yield "base", 0, 0, ROOT / "pi05_base"
    for rank in (32, 64):
        name = "holder_pi05_10demo" if rank == 32 else "holder_pi05_10demo_rank64"
        yield f"original10_r{rank}", 0, rank, ROOT.parent / name
    for n in (200, 500, 700, 1000):
        for rank in (32, 64):
            yield f"aug{n}_r{rank}", n, rank, ROOT / f"pi05_aug{n}_rank{rank}"


def outcome(rows):
    n = len(rows)
    success = sum(int(r["placed"]) for r in rows)
    return dict(success=success, evaluated=n, pct=(100*success/n if n else None))


def report(cache):
    poses = read(OUT / "poses.json")
    progress = read(ROOT / "progress.json")
    for seed in range(70000, progress["next_seed"]):
        if seed not in cache:
            a = read(ROOT / "attempts" / f"{seed}.json")
            cache[seed] = dict(xyz=a["start"], yaw=a["yaw"], success=a["success"], verified=a["verified"])
    production = [cache[s] for s in range(70000, progress["next_seed"])]
    pilot = read(ROOT / "pilot_results.json")
    generation = dict(attempts=len(production), raw_success=sum(a["success"] for a in production),
                      replay_verified=sum(a["verified"] for a in production), admitted=progress["verified"],
                      pilot_attempts=pilot["n"]*len(pilot["successes"]), pilot_success=sum(pilot["successes"].values()))
    assert generation["attempts"] == progress["attempts"]
    generation["all_attempts"] = generation["attempts"] + generation["pilot_attempts"]
    generation["all_raw_success"] = generation["raw_success"] + generation["pilot_success"]
    models = {}
    for label, n, rank, directory in conditions():
        train_file = directory / "training.json"
        train = read(train_file) if train_file.is_file() else {}
        manifest = ROOT / f"dataset{n}.json"
        train_poses = list(poses["original"].values())
        if n and manifest.is_file():
            seeds = read(manifest)["seeds"]
            assert len(set(seeds)) == len(seeds) == n
            stats = ROOT / f"training_data_{n}" / "train_stats.json"
            if stats.is_file():
                assert set(read(stats)["seeds"]) == set(map(int, poses["original"])) | set(seeds)
            train_poses.extend(cache[s] for s in seeds)
        episodes = []
        for p in sorted((directory / "episodes").glob("*.json"), key=lambda f:int(f.stem)):
            row = read(p)
            seed = row["seed"]
            assert seed == int(p.stem) and 0 <= seed < 50
            pose = poses["evaluation"][str(seed)]
            np.testing.assert_allclose(row["start_xyz"], pose["xyz"], rtol=0, atol=1e-7)
            assert not n or manifest.exists()
            assert (directory / row["video"]).stat().st_size > 0
            episodes.append(dict(seed=seed, steps=row["steps"], video=row["video"], grasped=row["grasped"],
                                 lifted=row["lifted"], placed=row["placed"], **geometries(pose, train_poses)))
        final = directory / "results.json"
        result = outcome(episodes)
        if final.is_file():
            assert len(episodes) == 50 and read(final)["placed"] == result["success"]
        status = ("complete" if final.is_file() else "evaluating" if episodes or (directory/"socket.txt").exists()
                  else "trained" if train else "training" if (directory/"history.jsonl").exists() else "queued")
        models[label] = dict(status=status, generated=n, source_training=10 if rank else 0, rank=rank,
                             planned_updates=2000 if rank else 0, completed_updates=train.get("step"),
                             full=result, grasp=sum(r["grasped"] for r in episodes), lift=sum(r["lifted"] for r in episodes),
                             unseen=outcome([r for r in episodes if r["new_xy_and_new_yaw"]]),
                             no_close=outcome([r for r in episodes if r["no_close_training_layout"]]))
        if episodes:
            save(OUT / f"{label}_videos.json", episodes)
    result = dict(time_utc=datetime.now(timezone.utc).isoformat(), generation=generation, models=models,
                  pose_protocol=dict(evaluation_seeds=[0,49], base_pose_reference="original10 (no weight updates)",
                                     distinct_xy_m=1e-6, distinct_yaw_rad=1e-6, near_xy_m=.01, near_yaw_deg=5,
                                     scope="within the existing reset distribution; no out-of-range claim"))
    save(OUT / "report.json", result)
    print(result["time_utc"], generation, {k:v["full"] for k,v in models.items() if v["full"]["evaluated"]}, flush=True)
    return all(x["status"] == "complete" for x in models.values())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--watch", action="store_true")
    args = cli.parse_args()
    OUT.mkdir(exist_ok=True)
    cache = {}
    with (OUT / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            if report(cache) or not args.watch:
                break
            time.sleep(90)
