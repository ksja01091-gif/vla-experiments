"""Audit frozen datasets, their actual sampled windows, held-out poses and episode outcomes."""
import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from report_protocol import ROOT, OUT, conditions, geometries, read, save


def audit():
    poses = read(OUT/"poses.json")
    original = poses["original"]
    ev = poses["evaluation"]
    datasets, failures = {}, {}
    previous = []
    for size in (200,500,700,1000):
        manifest = ROOT/f"dataset{size}.json"
        if not manifest.exists():
            continue
        m = read(manifest)
        seeds = m["seeds"]
        assert len(set(seeds)) == len(seeds) == size
        assert not (set(seeds) & (set(map(int, original)) | set(map(int, ev))))
        assert seeds[:len(previous)] == previous
        previous = seeds
        attempts = [read(ROOT/"attempts"/f"{s}.json") for s in seeds]
        assert all(r["verified"] for r in attempts)
        assert len({r["initial_hash"] for r in attempts}) == size
        train_poses = list(original.values()) + [dict(xyz=r["start"],yaw=r["yaw"]) for r in attempts]
        bins = Counter(r["bin"] for r in attempts)
        assert bins == Counter({int(k):v for k,v in m["counts"].items()})
        angle = np.rad2deg([r["yaw"] for r in attempts])
        xy = np.array([r["start"][:2] for r in attempts])
        by_pose = {k:geometries(v,train_poses) for k,v in ev.items()}
        entry = dict(prefix_checked=True, sources=10, augmented=size,
                     bins_xyz_yaw=[bins[b] for b in range(8)], split_xy_yaw=m["split_medians"],
                     xy_min_m=xy.min(0).tolist(),xy_max_m=xy.max(0).tolist(),
                     xy_bins_3x3_within_observed_range=np.histogram2d(*xy.T,bins=3)[0].astype(int).tolist(),
                     yaw_range_deg=[float(angle.min()),float(angle.max())],yaw_15deg_counts=np.histogram(angle,np.arange(0,91,15))[0].tolist(),
                     pick_source_counts=dict(Counter(r["indices"][0] for r in attempts)),
                     place_source_counts=dict(Counter(r["indices"][1] for r in attempts)),
                     unseen_seeds=[int(k) for k,v in by_pose.items() if v["new_xy_and_new_yaw"]],
                     no_close_seeds=[int(k) for k,v in by_pose.items() if v["no_close_training_layout"]])
        folder = ROOT/f"training_data_{size}"
        stats_file = folder/"train_stats.json"
        if stats_file.exists():
            stats = read(stats_file)
            assert stats["seeds"] == list(map(int, read(ROOT.parent/"holder_pi05_10demo/train_stats.json")["seeds"])) + seeds
            frames = stats["frames"]
            ordered = np.random.default_rng(777).integers(frames,size=(2000,8))
            sampled = np.load(folder/"sampled.npy")
            assert np.array_equal(np.unique(ordered),sampled)
            entry.update(frames=frames, drawn=ordered.size, distinct_starts=len(sampled), equivalent_epochs=ordered.size/frames)
        datasets[str(size)] = entry
    matched_file = ROOT/"diagnostic_replay_aug200_r32"/"matched_diagnoses.json"
    matches = {}
    if matched_file.exists():
        replay = read(matched_file)
        matches = {r["seed"]: r["diagnosis"] for r in replay["episodes"] if r["matched"]}
        save(OUT/"aug200_r32_replay_match.json", replay)
    labels = []
    for label, _, _, directory in conditions():
        counts = Counter()
        for f in (directory/"episodes").glob("*.json"):
            r = read(f)
            if "start_yaw" in r:
                delta = r["start_yaw"] - ev[str(r["seed"])]["yaw"]
                assert abs(np.arctan2(np.sin(delta),np.cos(delta))) < 1e-7
            if "diagnosis" in r:
                stage = r["diagnosis"]["stage"]
            elif label == "aug200_r32" and r["seed"] in matches:
                stage = matches[r["seed"]]
            elif r["placed"]:
                stage = "success"
            elif r["lifted"]:
                stage = "transport_or_placement_unresolved"
            elif r["grasped"]:
                stage = "lift_failure"
            else:
                stage = "approach_or_grasp_unresolved"
            counts[stage] += 1
        failures[label] = dict(counts)
        if (directory/"results.json").exists():
            labels.append(label)
    snap = dict(time_utc=datetime.now(timezone.utc).isoformat(),datasets=datasets,failures=failures,
                planned_updates=2000,batch_size=8,training_seed=777,eval_seeds=list(range(50)))
    if "1000" in datasets:
        # A common subset makes comparing generalization rates across model sizes meaningful.
        common = set(datasets["1000"]["no_close_seeds"])
        assert all(common.issubset(d["no_close_seeds"]) for d in datasets.values())
        snap["common_no_close_seeds"] = sorted(common)
        snap["common_no_close_scores"] = {}
        for label, _, _, directory in conditions():
            if label in labels:
                successes = sum(read(directory/"episodes"/f"{s}.json")["placed"] for s in common)
                snap["common_no_close_scores"][label] = dict(successes=successes,episodes=len(common))
    save(OUT/"audit.json",snap)
    print(snap["time_utc"],"datasets",list(datasets),"finished",labels,flush=True)
    return len(labels) == 11 and len(datasets) == 4 and matched_file.exists()


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    while True:
        if audit() or not args.watch:
            break
        time.sleep(180)
