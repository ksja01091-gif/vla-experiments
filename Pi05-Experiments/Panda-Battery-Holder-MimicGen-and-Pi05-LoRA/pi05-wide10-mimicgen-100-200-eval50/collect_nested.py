"""Collect nested, balanced sets from the wide-layout scripted source demonstrations."""
import hashlib
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from collect_verified import attempt
from pilot import METHODS, ROOT, SOURCE, WORKERS, initialize, write_json

OLD = ROOT.parent / "holder_pi05_mimicgen_paired1000_20261203"
WIDE = ROOT.parent / "panda_holder_pi05_wide10_r32_s777_2k_eval50_20261205"
SOURCE_SHA = "91f389cde5da5cdb1cee132751790171875e63dc79ed913c96d3062a0f45959f"
FIRST = 910000


def main():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA
    source_seeds = json.loads((WIDE / "train_stats.json").read_text())["seeds"]
    assert set(source_seeds) == set(range(862500, 862510))
    with h5py.File(SOURCE) as h:
        assert len(h["data"]) == 10
        assert sum(len(d["actions"]) for d in h["data"].values()) == 6049
    old_manifest = json.loads((OLD / "dataset200.json").read_text())
    assert old_manifest["selection"] == "mixed"
    limits = old_manifest["split_medians"]
    reference = json.loads((OLD / "assessment/poses.json").read_text())["evaluation"]
    held_out = np.array([[*p["xyz"][:2], p["yaw"]] for p in reference.values()])
    counts = Counter()
    selected, hashes = [], set()
    for folder in ("data", "attempts"):
        (ROOT / folder).mkdir(exist_ok=True)
    seed = FIRST
    started = time.monotonic()
    with ProcessPoolExecutor(WORKERS, initializer=initialize) as pool:
        for target in (100, 200):
            # Each of eight x/y/yaw cells gets 12 or 13 demos at 100, then 25 at 200.
            quotas = [target // 8 + int(i < target % 8) for i in range(8)]
            while len(selected) < target:
                if seed >= FIRST + 25000 or shutil.disk_usage(ROOT).free < 6 * 2**30:
                    raise RuntimeError(f"Budget reached at seed {seed}, bins {counts}")
                allowed = {i for i in range(8) if counts[i] < quotas[i]}
                jobs = [(s, METHODS[s % 2], limits, allowed) for s in range(seed, seed + WORKERS)]
                for row in pool.map(attempt, jobs):
                    b, key = row["bin"], row["initial_hash"]
                    if not row["verified"] or counts[b] >= quotas[b] or key in hashes:
                        continue
                    pose = [*row["start"][:2], row["yaw"]]
                    if np.isclose(held_out, pose, rtol=0, atol=1e-7).all(axis=1).any():
                        continue
                    selected.append(row["seed"])
                    counts[b] += 1
                    hashes.add(key)
                seed += WORKERS
                progress = dict(target=target, verified=len(selected), attempts=seed-FIRST,
                                next_seed=seed, bins=dict(counts), seconds=time.monotonic()-started)
                write_json(ROOT / "progress.json", progress)
                print(f"COLLECT {len(selected)}/{target} | attempts={seed-FIRST} | bins={dict(counts)}", flush=True)
            manifest = dict(seeds=selected, counts=dict(counts), split_medians=limits, selection="mixed",
                            source_count=10, source_seeds=source_seeds, source_sha256=SOURCE_SHA,
                            generation_attempts=seed-FIRST, workers=WORKERS)
            path = ROOT / f"dataset{target}.json"
            if path.exists():
                assert json.loads(path.read_text()) == json.loads(json.dumps(manifest))
            else:
                write_json(path, manifest)
            print(f"FROZEN {target} unique verified augmentations", flush=True)


if __name__ == "__main__":
    main()
