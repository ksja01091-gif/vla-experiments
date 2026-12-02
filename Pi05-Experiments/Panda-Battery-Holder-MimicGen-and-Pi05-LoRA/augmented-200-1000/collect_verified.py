"""Generate disjoint poses and independently replay each accepted episode with two cameras."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import time

import numpy as np
from augment_one_verified import record
from pilot import METHODS, PILOT, ROOT, WORKERS, initialize, seed_constructor, trial, write_json

FIRST_SEED = 70000


def attempt(job):
    seed, method, limits, allowed = job
    path = ROOT / "data" / f"{seed}.h5"
    info = ROOT / "attempts" / f"{seed}.json"
    if info.exists():
        return json.loads(info.read_text())
    row, actions, initial, end = trial(seed, method)
    x, y = row["start"][:2]
    b = int(x >= limits[0])*4 + int(y >= limits[1])*2 + int(row["yaw"] >= limits[2])
    row.update(bin=b, verified=False)
    if row["success"] and b in allowed:
        partial = path.with_suffix(".partial.h5")
        partial.unlink(missing_ok=True)
        try:
            seed_constructor(seed)
            record(partial, {**row, "source_indices":row["indices"]}, actions, initial, end)
        except (AssertionError, ValueError) as err:
            row["replay_error"] = str(err)
            partial.unlink(missing_ok=True)
        else:
            partial.replace(path)
            row["verified"] = True
    write_json(info, row)
    return row


def main():
    decision = json.loads((ROOT / "pilot_results.json").read_text())
    pilot = [json.loads(p.read_text()) for p in sorted(PILOT.glob("*-same.json"))]
    assert len(pilot) == 50
    limits = np.median([[*r["start"][:2], r["yaw"]] for r in pilot],axis=0).tolist()
    for folder in ("data", "attempts"):
        (ROOT/folder).mkdir(exist_ok=True)
    seeds = []
    counts = Counter()
    current = FIRST_SEED
    start = time.monotonic()
    success_hashes = set()
    with ProcessPoolExecutor(WORKERS, initializer=initialize) as pool:
        for target in (200, 1000):
            if target == 200:
                quotas = [25]*8
            else:
                quotas = [125]*8
            while len(seeds) < target:
                if current > FIRST_SEED + 25000:
                    raise RuntimeError(f"Sampling budget reached; coverage counts={counts}")
                if shutil.disk_usage(ROOT).free < 7*2**30:
                    raise RuntimeError("Less than 7 GiB free; preserve completed episodes.")
                allowed = set(b for b in range(8) if counts[b] < quotas[b])
                jobs = []
                for seed in range(current, current+WORKERS):
                    method = decision["selected"]
                    if method == "mixed":
                        method = METHODS[seed % 2]
                    jobs.append((seed,method,limits,allowed))
                for row in pool.map(attempt,jobs):
                    seed, b = row["seed"], row["bin"]
                    if row["verified"] and counts[b] < quotas[b] and row["initial_hash"] not in success_hashes:
                        seeds.append(seed)
                        counts[b] += 1
                        success_hashes.add(row["initial_hash"])
                current += len(jobs)
                print(f"COLLECT {len(seeds)}/{target} verified | attempts={current-FIRST_SEED} | bins={dict(counts)}",flush=True)
                write_json(ROOT/"progress.json",dict(target=target, verified=len(seeds), attempts=current-FIRST_SEED,
                           counts=counts, next_seed=current, seconds_this_session=time.monotonic()-start))
            write_json(ROOT/f"dataset{target}.json",dict(seeds=seeds,split_medians=limits,counts=counts,
                       selection=decision["selected"],source_count=10))


if __name__ == "__main__":
    main()
