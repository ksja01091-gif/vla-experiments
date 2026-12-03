"""Compare seed-level outcomes against the original10 baseline and verify saved videos."""
import csv
import fcntl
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
def publish(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


with (root/"comparison.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    publish(run/"verified_summary.json", entry)
    all_entries = [read_json(p) for p in root.glob("pi05_aug*_rank*/verified_summary.json")]
    publish(root/"comparison.json", sorted(all_entries, key=lambda e: (e["generated"], e["rank"])))
    pair = [root/f"pi05_aug{size}_rank{rank}" for size in (500, 1000)]
    if all((folder/"verified_summary.json").is_file() for folder in pair):
        groups = {"both": [], "only_500": [], "only_1000": [], "neither": []}
        for seed in range(50):
            a, b = [read_json(folder/"episodes"/f"{seed}.json") for folder in pair]
            np.testing.assert_allclose(a["start_xyz"], b["start_xyz"], rtol=0, atol=1e-7)
            key = ("neither", "only_1000", "only_500", "both")[2*int(a["placed"])+int(b["placed"])]
            groups[key].append(seed)
        publish(root/f"paired_500_vs_1000_rank{rank}.json", {"metric": "placed", "rank": rank,
            "counts": {k: len(v) for k, v in groups.items()}, "seeds": groups})
print("VERIFIED",entry,flush=True)
