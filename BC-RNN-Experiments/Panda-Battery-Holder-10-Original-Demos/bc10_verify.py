"""Verify each recorded episode and save one row per held-out layout."""
import csv
import json
from pathlib import Path
import subprocess
import sys


def main(root):
    result = json.loads((root / "results.json").read_text())
    source = json.loads((root / "data" / "training_manifest.json").read_text())
    assert result["eval_seeds"] == list(range(50))
    assert len(source) == 10 and not set(row["seed"] for row in source).intersection(result["eval_seeds"])
    counts = {"grasped": 0, "lifted": 0, "placed": 0}
    table = []
    for seed in result["eval_seeds"]:
        row = json.loads((root / "episodes" / f"{seed}.json").read_text())
        assert row["seed"] == seed and 0 < row["steps"] <= result["max_steps"]
        assert row["placed"] <= row["lifted"] <= row["grasped"]
        assert row["placed"] == row["success"]
        video = root / row["video"]
        output = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                          "-count_frames", "-show_entries", "stream=nb_read_frames",
                                          "-of", "csv=p=0", str(video)], text=True)
        n_frames = int(output.strip())
        assert n_frames == (row["steps"] + 4) // 5, (seed, n_frames, row["steps"])
        for k in counts:
            counts[k] += row[k]
        table.append([seed, *row["start_xyz"], row["steps"], row["grasped"], row["lifted"],
                      row["placed"], n_frames, row["video"]])
    assert all(counts[k] == result[k] for k in counts)
    assert 2 * counts["placed"] == result["success_pct"]
    with (root / "eval50.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["seed", "start_x_m", "start_y_m", "start_z_m", "steps", "grasped",
                         "lifted", "placed", "video_frames", "video"])
        writer.writerows(table)
    print("Verified episodes, complete videos and aggregate:", len(table), counts)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
