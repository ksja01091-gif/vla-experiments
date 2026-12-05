"""Verify the paired conditions, nested training sets and measured evaluation outcomes."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
prior = root.parent / "holder_pi05_mimicgen_paired1000_20261203"
baseline = root.parent / "panda_holder_pi05_wide10_r32_s777_2k_eval50_20261205"


def read(path):
    return json.loads(path.read_text())


def main():
    poses = read(prior / "assessment/poses.json")["evaluation"]
    source_ids = read(baseline / "train_stats.json")["seeds"]
    folders = [baseline, root/"pi05_aug100_rank32", root/"pi05_aug200_rank32"]
    reference = read(baseline/"training.json")
    subsets = []
    stages = {}
    for n, folder in zip((100, 200), folders[1:]):
        manifest = read(root/f"dataset{n}.json")
        seeds = manifest["seeds"]
        stats = read(folder/"train_stats.json")
        train = read(folder/"training.json")
        assert len(set(seeds)) == n and not set(range(50)).intersection(seeds)
        assert stats["seeds"] == source_ids + seeds
        assert all(train[k] == reference[k] for k in ("rank","seed","batch_size","updates","lora_modules","pretrained","replan","chunk_size"))
        assert read(folder/"verified_summary.json")["video_count"] == 50
        subsets.append(seeds)
        stages[n] = Counter(read(folder/"episodes"/f"{s}.json")["diagnosis"]["stage"] for s in range(50))
    assert subsets[1][:100] == subsets[0]
    rows = []
    for s in range(50):
        episodes = [read(f/"episodes"/f"{s}.json") for f in folders]
        row = {"seed": s}
        for name, episode in zip(("original10","aug100","aug200"), episodes):
            assert episode["seed"] == s
            np.testing.assert_allclose(episode["start_xyz"],poses[str(s)]["xyz"],rtol=0,atol=1e-7)
            if "start_yaw" in episode:
                assert abs(np.angle(np.exp(1j*(episode["start_yaw"]-poses[str(s)]["yaw"])))) < 1e-6
            assert episode["placed"] <= episode["lifted"] <= episode["grasped"]
            for k in ("grasped","lifted","placed"):
                row[f"{name}_{k}"] = episode[k]
        rows.append(row)
    with (root/"paired50.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("STAGES",stages)
    summary = {name:{k:sum(r[f"{name}_{k}"] for r in rows) for k in ("grasped","lifted","placed")}
               for name in ("original10","aug100","aug200")}
    (root/"paired_summary.json").write_text(json.dumps(dict(metrics=summary,stages=stages,paired_seeds=50),indent=2))
    print("PAIRED", summary, flush=True)


if __name__ == "__main__":
    main()
