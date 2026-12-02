"""Compare seed-level outcomes against the original10 baseline and verify saved videos."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
n, rank = map(int,sys.argv[1:])
run = root / f"pi05_aug{n}_rank{rank}"
base = root.parent / ("holder_pi05_10demo" if rank == 32 else "holder_pi05_10demo_rank64")


def read_json(path):
    return json.loads(path.read_text())


rows = []
for seed in range(50):
    ep = read_json(run/"episodes"/f"{seed}.json")
    ref = read_json(base/"episodes"/f"{seed}.json")
    assert ep["seed"] == ref["seed"] == seed
    np.testing.assert_allclose(ep["start_xyz"],ref["start_xyz"],rtol=0,atol=1e-7)
    frames = subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=nb_frames","-of","csv=p=0",str(run/ep["video"])],text=True)
    assert int(frames.strip()) == (ep["steps"]+4)//5
    rows.append({k:ep[k] for k in ("seed","steps","grasped","lifted","placed","video")})
with (run/"eval50.csv").open("w",newline="") as stream:
    w = csv.DictWriter(stream,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
results = read_json(run/"results.json")
tr = read_json(run/"training.json")
assert all(results[k] == sum(row[k] for row in rows) for k in ("grasped","lifted","placed"))
assert tr["seed"] == 777 and tr["rank"] == rank and tr["updates"] == 2000
entry = dict(generated=n, original=10, rank=rank, grasp=results["grasped"],lift=results["lifted"],
    place=results["placed"],n_eval=50,training_seconds=tr["training_seconds"],peak_gib=tr["peak_allocated_gib"],
    baseline_original10=read_json(base/"results.json")["placed"], video_count=50)
(run/"verified_summary.json").write_text(json.dumps(entry,indent=2))
all_entries = [read_json(p) for p in sorted(root.glob("pi05_aug*_rank*/verified_summary.json"))]
(root/"comparison.json").write_text(json.dumps(all_entries,indent=2))
print("VERIFIED",entry,flush=True)
