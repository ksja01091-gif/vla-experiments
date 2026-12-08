import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
OLD = PROJECT / "panda_holder_pi05_wide10_aug100_200_20261205"
WIDE = PROJECT / "panda_holder_wide10_20261205_v1"
REC = PROJECT / "panda_holder_20src_regrasp_mimicgen_aug100_20261207"
EXT = PROJECT / "panda_holder_regrasp20_aug500_pi05_r32_50k_20261207"
REFERENCE = PROJECT / "panda_holder_pi05_aug100_8k16k_20261206" / "step50000"


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


PLAN = read(ROOT / "conditions.json")
SIZES = PLAN["augmented_sizes"]


def freeze(group, n, originals, additions):
    parents = PLAN["experiments"][group]["source_count"]
    assert len(originals) == parents and n in SIZES and len(additions) == n
    rows = originals + additions
    assert len({r["seed"] for r in rows}) == len(rows)
    for row in rows:
        assert Path(row["actions"]).is_file() and Path(row["images"]).is_file()
        assert 0 <= row["start"] < row["steps"]
    path = ROOT / group / f"split-{n}.json"
    if n != SIZES[0]:
        previous = read(path.with_name(f"split-{SIZES[SIZES.index(n)-1]}.json"))
        assert rows[:len(previous)] == previous, f"Non-nested split: {group}/{n}"
    if path.exists():
        assert read(path) == rows
    else:
        write(path, rows)
    print(f"{group}: {parents} original + {n} augmented", flush=True)


def source_rows(folder):
    return [dict(seed=r["seed"], actions=str(folder/"sources"/f"seed-{r['seed']}.npz"),
                 images=str(folder/"rgb"/f"seed-{r['seed']}.h5"), group="", start=0, steps=r["steps"])
            for r in read(folder/"manifest.json")["episodes"]]


def augmented_row(row, file, start=0):
    return dict(seed=row["seed"], actions=str(file), images=str(file), group="observations",
                start=start, steps=row["steps"])


if __name__ == "__main__":
    jobs = [dict(group=g, original=v["source_count"], augmented=n, checkpoints=v["checkpoints"])
            for g, v in PLAN["experiments"].items() for n in SIZES]
    write(ROOT / "jobs.json", jobs)
    print(f"{len(jobs)} training conditions; {sum(len(j['checkpoints'])*50 for j in jobs)} evaluation episodes")
