"""Freeze nested prefixes of the existing collector's accepted episodes."""
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def accepted(root, base, progress):
    # The collector finishes a worker batch before switching from 25 to 125 per
    # bin. A verified attempt from the tail of that batch may be outside the 200.
    match = re.search(r"^COLLECT 200/200 verified \| attempts=(\d+)", (root/"pipeline.log").read_text(), re.M)
    if not match:
        raise ValueError("Missing 200-episode collector boundary")
    seeds = list(base["seeds"])
    counts = Counter()
    hashes = set()

    def add(row):
        counts[row["bin"]] += 1
        hashes.add(row["initial_hash"])

    for seed in seeds:
        add(read(root/"attempts"/f"{seed}.json"))
    assert len(seeds) == len(hashes) == 200 and all(counts[b] == 25 for b in range(8))
    for seed in range(70000 + int(match[1]), progress["next_seed"]):
        row = read(root/"attempts"/f"{seed}.json")
        if row["verified"] and counts[row["bin"]] < 125 and row["initial_hash"] not in hashes:
            seeds.append(seed)
            add(row)
    assert len(seeds) == progress["verified"]
    assert dict(counts) == {int(k): v for k, v in progress["counts"].items()}
    return seeds


def freeze(root, n):
    base = read(root/"dataset200.json")
    final = root/"dataset1000.json"
    if final.exists():
        seeds = read(final)["seeds"]
        assert len(seeds) == 1000
    else:
        progress = read(root/"progress.json")
        if progress["verified"] < n:
            return False
        seeds = accepted(root, base, progress)
    assert seeds[:200] == base["seeds"]
    for size in (500, 700):
        if size > n:
            break
        subset = seeds[:size]
        assert len(subset) == len(set(subset)) == size
        out = root/f"dataset{size}.json"
        if out.exists():
            assert read(out)["seeds"] == subset
            continue
        counts = Counter(read(root/"attempts"/f"{s}.json")["bin"] for s in subset)
        assert all((root/"data"/f"{s}.h5").is_file() for s in subset)
        temp = out.with_suffix(".milestone.tmp")
        temp.write_text(json.dumps({**base, "seeds": subset, "counts": counts}, indent=2))
        temp.replace(out)
        print(f"FROZEN {size} verified episodes; bins={dict(counts)}", flush=True)
    return True


if __name__ == "__main__":
    n = int(sys.argv[1])
    if n not in (200, 500, 700, 1000):
        raise ValueError(n)
    while not (ROOT/"dataset200.json").exists():
        time.sleep(30)
    if n == 1000:
        while not (ROOT/"dataset1000.json").exists():
            time.sleep(30)
    if n != 200:
        while not freeze(ROOT, n):
            time.sleep(30)
