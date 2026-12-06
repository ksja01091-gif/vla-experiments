"""Compare the same policy at 2k and 4k on matched poses and confirm all 50 videos."""
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np


root = Path(__file__).resolve().parent
baseline = Path(json.loads((root / "prepared.json").read_text())["baseline"])
read = lambda p: json.loads(p.read_text())
training = read(root / "training.json")
assert (training["step"], training["rank"], training["batch_size"], training["seed"]) == (4000,32,8,777)
metrics = ("grasped", "lifted", "placed")
rows = []
stages = Counter()
for seed in range(50):
    old, new = [read(folder / "episodes" / f"{seed}.json") for folder in (baseline, root)]
    assert old["seed"] == new["seed"] == seed
    np.testing.assert_allclose(new["start_xyz"], old["start_xyz"], rtol=0, atol=1e-7)
    assert abs(np.angle(np.exp(1j*(new["start_yaw"]-old["start_yaw"])))) < 1e-6
    video = root / new["video"]
    frames = subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
        "stream=nb_frames","-of","csv=p=0",str(video)],text=True)
    assert int(frames) == (new["steps"]+4)//5
    row = dict(seed=seed, video=new["video"], step4k_stage=new["diagnosis"]["stage"])
    stages[row["step4k_stage"]] += 1
    for metric in metrics:
        row["step2k_"+metric] = old[metric]
        row["step4k_"+metric] = new[metric]
    rows.append(row)
with (root / "paired50.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
summary = dict(n_eval=50, videos=50, stage_counts=stages,
    cumulative_training_seconds=training["training_seconds"],
    additional_training_seconds=round(training["training_seconds"]-read(baseline/"training.json")["training_seconds"],2),
    peak_gpu_gib_continuation=training["peak_allocated_gib"], metrics={})
for metric in metrics:
    left, right = "step2k_"+metric, "step4k_"+metric
    summary["metrics"][metric] = dict(step2000=sum(r[left] for r in rows), step4000=sum(r[right] for r in rows),
        gained=[r["seed"] for r in rows if r[right] and not r[left]],
        lost=[r["seed"] for r in rows if r[left] and not r[right]])
    assert summary["metrics"][metric]["step4000"] == read(root/"results.json")[metric]
(root/"verified.tmp").write_text(json.dumps(summary,indent=2))
(root/"verified.tmp").replace(root/"verified_summary.json")
print("VERIFIED", summary, flush=True)
