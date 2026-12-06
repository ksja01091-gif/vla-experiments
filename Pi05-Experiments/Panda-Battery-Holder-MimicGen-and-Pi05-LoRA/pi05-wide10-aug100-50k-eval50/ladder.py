"""Continue the original frozen 110-demo experiment; verify paired starts and recorded outcomes."""
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parent
FOUR = ROOT.parent / "panda_holder_pi05_wide10_aug100_r32_steps4000_20261206"
PARENT = ROOT.parent / "panda_holder_pi05_wide10_aug100_200_20261205"
TWO = PARENT / "pi05_aug100_rank32"
ORIGINAL = ROOT.parent / "panda_holder_pi05_wide10_r32_s777_2k_eval50_20261205"
CAMERAS = {"external": "agentview", "wrist": "robot0_eye_in_hand"}
METRICS = ("grasped", "lifted", "placed")


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(steps):
    return {2000: TWO, 4000: FOUR}.get(steps, ROOT / f"step{steps}")


def cache():
    stats = read(FOUR / "train_stats.json")
    original_seeds = read(ORIGINAL / "train_stats.json")["seeds"]
    augmented = read(PARENT / "dataset100.json")["seeds"]
    assert stats["seeds"] == original_seeds + augmented
    assert (len(original_seeds), len(augmented), len(set(stats["seeds"]))) == (10, 100, 110)
    ends = np.load(FOUR / "end.npy", mmap_mode="r")
    n = len(ends)
    assert n == 68529
    assert shutil.disk_usage(ROOT).free > 2 * n * 128 * 128 * 3 + 1024**3
    for key, source_name in CAMERAS.items():
        array = np.lib.format.open_memmap(ROOT / f"{key}.tmp.npy", mode="w+", dtype="u1", shape=(n,128,128,3))
        src = np.load(ORIGINAL / f"{key}.npy", mmap_mode="r")
        offset = len(np.load(ORIGINAL / "end.npy", mmap_mode="r"))
        assert len(src) == offset
        for start in range(0, offset, 64):
            array[start:min(start+64,offset)] = src[start:start+64]
        for seed in augmented:
            with h5py.File(PARENT / "data" / f"{seed}.h5") as f:
                assert f.attrs["seed"] == seed and f.attrs["replay_placed"]
                frames = f["observations"][source_name]
                length = len(f["actions"])
                assert len(frames) == length and frames.dtype == np.uint8 and frames.shape[1:] == array.shape[1:]
                assert ends[offset] == offset + length - 1
                for start in range(0, length, 64):
                    stop = min(start+64, length)
                    array[offset+start:offset+stop] = frames[start:stop]
                offset += length
        assert offset == n
        for old in (TWO, FOUR):
            ids = np.load(old / "sampled.npy")
            reference = np.load(old / f"{key}.npy", mmap_mode="r")
            for start in range(0, len(ids), 64):
                np.testing.assert_array_equal(array[ids[start:start+64]], reference[start:start+64])
        array.flush()
        del array
        (ROOT / f"{key}.tmp.npy").replace(ROOT / f"{key}.npy")
        print(f"{key}: verified against both earlier training caches", flush=True)
    np.save(ROOT / "sampled.npy", np.arange(n))
    manifest = dict(original=10, augmented=100,frames=n,rank=32,batch_size=8,training_seed=777,
        eval_seeds=list(range(50)),data_sha256=digest(PARENT/"dataset100.json"),
        normalization_sha256=digest(FOUR/"train_stats.json"),eval_code_sha256=digest(FOUR/"pi05_10_eval.py"),
        steps=[2000,4000,8000,16000],baseline_folder=str(FOUR),initial_checkpoint_sha256=digest(FOUR/"train-resume.pt"))
    save(ROOT/"prepared.json", manifest)


def setup(steps):
    here = stage(steps)
    here.mkdir(exist_ok=True)
    source_step = 16000 if steps == 50000 else steps//2
    previous = stage(source_step)
    assert read(previous/"training.json")["step"] == source_step
    for name in ("base","deps","state.npy","action.npy","end.npy","train_stats.json","external.npy","wrist.npy","sampled.npy"):
        src = (ROOT if name in ("external.npy","wrist.npy","sampled.npy") else FOUR) / name
        link = here / name
        if not link.exists():
            link.symlink_to(src.resolve(strict=True))
        assert link.resolve() == src.resolve()
    for name in ("pi05_10_eval.py","failure_stages.py"):
        shutil.copyfile(FOUR/name, here/name)
    policy = (FOUR/"pi05_10_policy.py").read_text()
    assert policy.count("STEPS = 4000\n") == 1
    (here/"pi05_10_policy.py").write_text(policy.replace("STEPS = 4000\n", f"STEPS = {steps}\n"))
    resume = here/"train-resume.pt"
    source = previous/resume.name
    if not resume.exists():
        tmp = here/"initial_checkpoint.tmp"
        shutil.copyfile(source, tmp)
        assert digest(tmp) == digest(source)
        tmp.replace(resume)
    save(here/"continuation.json", dict(previous_step=source_step, target=steps,
        source_sha256=digest(source), source=str(source), protocol=read(ROOT/"prepared.json")))


def verify(steps):
    here = stage(steps)
    milestones = [2000,4000,8000,50000] if steps == 50000 else [s for s in (2000,4000,8000,16000,32000) if s <= steps]
    rows = []
    for seed in range(50):
        ref = read(TWO/"episodes"/f"{seed}.json")
        row = dict(seed=seed)
        for s in milestones:
            trial = read(stage(s)/"episodes"/f"{seed}.json")
            assert trial["seed"] == seed
            np.testing.assert_allclose(ref["start_xyz"],trial["start_xyz"],rtol=0,atol=1e-7)
            assert abs(np.angle(np.exp(1j*(ref["start_yaw"]-trial["start_yaw"])))) < 1e-6
            row.update({f"step{s}_{m}":int(trial[m]) for m in METRICS})
        video = here/trial["video"]
        count = subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
            "stream=nb_frames","-of","csv=p=0",str(video)],text=True)
        assert int(count) == (trial["steps"]+4)//5
        rows.append(row)
    with (here/"paired50.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    metrics = {}
    for s in milestones:
        tr = read(stage(s)/"training.json")
        assert (tr["step"],tr["rank"],tr["seed"],tr["batch_size"]) == (s,32,777,8)
        counts = {m:sum(row[f"step{s}_{m}"] for row in rows) for m in METRICS}
        res = read(stage(s)/"results.json")
        assert counts == {m:res[m] for m in METRICS}
        metrics[str(s)] = dict(**counts,training_seconds=tr["training_seconds"])
    save(here/"verified_summary.json",dict(metrics=metrics,episodes=50,videos=50,paired_initial_poses=50))
    print("Verified paired results", metrics,flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "cache":
        cache()
    else:
        {"setup":setup,"verify":verify}[sys.argv[1]](int(sys.argv[2]))
