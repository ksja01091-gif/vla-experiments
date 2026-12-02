"""Check the initial layouts against BC-RNN and verify the frames of all 50 videos."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def main(root, bc_csv):
    result = json.loads((root / "results.json").read_text())
    stats = json.loads((root / "train_stats.json").read_text())
    assert stats["frames"] == 5603 and len(stats["seeds"]) == 10
    assert not set(stats["seeds"]).intersection(result["eval_seeds"])
    with bc_csv.open() as f:
        original = {int(row["seed"]): row for row in csv.DictReader(f)}
    assert set(original) == set(range(50)) and result["eval_seeds"] == list(range(50))
    table = []
    for seed in range(50):
        row = json.loads((root / "episodes" / f"{seed}.json").read_text())
        assert row["seed"] == seed and row["placed"] <= row["lifted"] <= row["grasped"]
        assert 1 <= row["steps"] <= 800 and row["success"] == row["placed"]
        np.testing.assert_allclose(row["start_xyz"], [float(original[seed][f"start_{axis}_m"]) for axis in "xyz"], atol=1e-7, rtol=0)
        n = int(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
                      "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(root / row["video"])],text=True).strip())
        assert n == (row["steps"]+4)//5
        table.append(dict(seed=seed,steps=row["steps"],grasped=row["grasped"],lifted=row["lifted"],
                          placed=row["placed"],video_frames=n,video=row["video"]))
    for k in ("grasped","lifted","placed"):
        assert sum(r[k] for r in table) == result[k]
    with (root / "eval50.csv").open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("Verified 50 initial poses, outcomes and videos.", flush=True)


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
