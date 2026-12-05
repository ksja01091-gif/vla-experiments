"""Verify identical settings and layouts, then compare the 50 model-controlled rollouts."""
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

KEYS = ("grasped", "lifted", "placed")


def load(directory, name):
    return json.loads((directory / name).read_text())


def main():
    current = Path(__file__).resolve().parent
    reference = current.parent / "holder_pi05_10demo"
    old, new = (load(d, "training.json") for d in (reference, current))
    settings = ("seed", "rank", "batch_size", "step", "updates", "chunk_size",
                "replan", "pretrained", "lora_modules", "trainable_parameters")
    assert all(old[k] == new[k] for k in settings)
    codes = {}
    for name in ("pi05_10_policy.py", "pi05_10_prepare.py", "pi05_10_eval.py", "pi05_10_run.sh"):
        buf = (current / name).read_bytes()
        assert buf == (reference / name).read_bytes()
        codes[name] = hashlib.sha256(buf).hexdigest()
    stats = [load(d, "train_stats.json") for d in (reference, current)]
    assert [s["frames"] for s in stats] == [5603, 6049]
    assert all(len(set(s["seeds"])) == 10 for s in stats)
    assert not set(stats[0]["seeds"]).intersection(stats[1]["seeds"])
    sums = [load(d, "results.json") for d in (reference, current)]
    assert all(s["eval_seeds"] == list(range(50)) for s in sums)
    assert len(list((current / "videos").glob("*.mp4"))) == 50
    rows = []
    deltas = {k: {"old_only": [], "new_only": [], "both": [], "neither": []} for k in KEYS}
    poses = load(current.parent / "holder_pi05_mimicgen_paired1000_20261203/assessment", "poses.json")["evaluation"]
    for seed in range(50):
        path = f"episodes/{seed}.json"
        before, after = [load(d, path) for d in (reference, current)]
        difference = np.max(np.abs(np.array(before["start_xyz"]) - after["start_xyz"]))
        assert difference <= 1e-7 and before["seed"] == after["seed"] == seed
        np.testing.assert_allclose(after["start_xyz"], poses[str(seed)]["xyz"], rtol=0, atol=1e-7)
        assert after["placed"] <= after["lifted"] <= after["grasped"] and after["placed"] == after["success"]
        clip = current / after["video"]
        count = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                    "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(clip)], text=True)
        assert int(count) == (after["steps"] + 4)//5
        row = dict(seed=seed, x_m=after["start_xyz"][0], y_m=after["start_xyz"][1], z_m=after["start_xyz"][2],
                   matched_reference_yaw_rad=poses[str(seed)]["yaw"], max_xyz_diff_m=float(difference),
                   old_steps=before["steps"], new_steps=after["steps"], new_video=after["video"])
        for k in KEYS:
            a, b = before[k], after[k]
            row["old_" + k], row["new_" + k] = a, b
            group = ("both" if a else "new_only") if b else ("old_only" if a else "neither")
            deltas[k][group].append(seed)
        rows.append(row)
    outcomes = {}
    for k in KEYS:
        a, b = (sum(row[p + "_" + k] for row in rows) for p in ["old", "new"])
        assert (a, b) == tuple(s[k] for s in sums)
        outcomes[k] = dict(old=a, new=b, change=b-a, change_percentage_points=2*(b-a), **deltas[k])
    with (current / "paired_eval50.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(eval_episodes=len(rows), max_start_xyz_difference_m=max(r["max_xyz_diff_m"] for r in rows),
                   training_frames=[s["frames"] for s in stats], training_seconds=new["training_seconds"],
                   code_sha256=codes, metrics=outcomes)
    (current / "paired_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
