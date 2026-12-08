"""Build nested sets, retaining earlier successes and balancing each extension."""
import collections
import hashlib
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import EXT, OLD, REC, ROOT, SIZES, WIDE, augmented_row, freeze, read, source_rows, write


def regrasp(first_only=False):
    assert read(REC/"quality_report.json")["accepted_and_replayed"] == 100
    initial = read(REC/"training_index.json")["episodes"]
    def convert(row):
        return dict(seed=row["seed"], actions=str(REC/row["actions_file"]), images=str(REC/row["observation_file"]),
                    group=row["observation_prefix"].rstrip("/"), start=row["train_span"][0], steps=row["steps"])
    sources = [convert(r) for r in initial if not r["generated"]]
    episodes = [convert(r) for r in initial if r["generated"]]
    freeze("regrasp", 100, sources, episodes)
    if first_only:
        return
    sys.path[:0] = [str(EXT), str(REC), str(WIDE)]
    import additional
    assert additional.ROOT == EXT
    for name in ("data", "attempts", "accepted"):
        (EXT/name).mkdir(exist_ok=True)
    hashes = {r["initial_hash"] for r in read(REC/"dataset100.json")["verified_episodes"]}
    assert len(hashes) == 100
    workers = int(os.environ.get("HOLDER_WORKERS", "4"))
    with ProcessPoolExecutor(workers) as pool:
        for n in SIZES[1:]:
            jobs = [(i, s) for s in range(len(episodes)//20, n//20) for i in range(20)]
            for r in pool.map(additional.generate_one, jobs):
                assert r["accepted"] and r["independent_pose"] and r["replay_placed"] and r["replay_lifted"]
                assert r["initial_hash"] not in hashes
                hashes.add(r["initial_hash"])
                start = r["changes"][1] if r["recovery"] else 0
                episodes.append(augmented_row(r, EXT/r["file"], start))
            freeze("regrasp", n, sources, episodes)


def worker_init(folder, source):
    import pilot, collect_verified
    pilot.ROOT = collect_verified.ROOT = folder
    pilot.SOURCE = source
    pilot.initialize()


def attempt_packed(job):
    import collect_verified
    from rgb_store import pack
    row = collect_verified.attempt(job)
    if row["verified"]:
        h5 = collect_verified.ROOT/"data"/f"{row['seed']}.h5"
        archive = h5.with_suffix(".packed.h5")
        if not archive.exists():
            tmp = h5.with_suffix(".packing")
            pack(h5, tmp)
            tmp.replace(archive)
        if h5.exists():
            h5.unlink()  # Only the new worker output, after byte-verified RGB packing.
    return row


def regular(group):
    sys.path[:0] = [str(OLD), str(EXT)]
    from pilot import METHODS
    folder = ROOT/group
    for name in ("data", "attempts"):
        (folder/name).mkdir(parents=True, exist_ok=True)
    original = (WIDE if group=="standard" else folder)/"dataset"
    source = original/"mimicgen_sources.hdf5"
    sources = source_rows(original)
    medians = read(OLD/"dataset200.json")["split_medians"]
    reference = read(REC/"reference_poses.json")["evaluation"]
    xy = np.array([row["xyz"][:2] for row in reference.values()])
    yaw = np.array([row["yaw"] for row in reference.values()])
    episodes, hashes, counts = [], set(), collections.Counter()
    first = 910000
    seed = first
    if group == "standard":
        assert hashlib.sha256(source.read_bytes()).hexdigest() == read(OLD/"dataset200.json")["source_sha256"]
        seeds = read(OLD/"dataset200.json")["seeds"]
        assert seeds[:100] == read(OLD/"dataset100.json")["seeds"]
        for s in seeds:
            r = read(OLD/"attempts"/f"{s}.json")
            assert r["verified"] and r["initial_hash"] not in hashes
            hashes.add(r["initial_hash"])
            counts[r["bin"]] += 1
            episodes.append(augmented_row(r, OLD/"data"/f"{s}.h5"))
            if len(episodes)==100:
                freeze(group, 100, sources, episodes)
        seed = read(OLD/"progress.json")["next_seed"]
    workers = int(os.environ.get("HOLDER_WORKERS", "4"))
    # Bounded, deterministic job order. Retrying reads cached per-seed attempts.
    with ProcessPoolExecutor(workers, initializer=worker_init, initargs=(folder, source)) as pool:
        for n in SIZES:
            if len(episodes)>n:
                continue
            quotas = [(n//8)+int(i < n%8) for i in range(8)]
            while len(episodes)<n:
                if shutil.disk_usage(folder).free < 2*1024**3:
                    raise OSError("HPC home has less than 2 GiB free")
                if seed >= first + 25000:
                    raise RuntimeError(f"No coverage for requested strata at {seed}, {counts}")
                bins = {i for i in range(8) if counts[i]<quotas[i]}
                jobs = [(s, METHODS[s%2], medians, bins) for s in range(seed,seed+workers)]
                for r in pool.map(attempt_packed,jobs):
                    b = r["bin"]
                    if not r["verified"] or counts[b]>=quotas[b] or r["initial_hash"] in hashes:
                        continue
                    if np.any((np.linalg.norm(xy-r["start"][:2],axis=1)<.001)
                              & (np.abs(np.angle(np.exp(1j*(yaw-r["yaw"]))))<np.deg2rad(1))):
                        continue
                    counts[b] += 1
                    hashes.add(r["initial_hash"])
                    episodes.append(augmented_row(r,folder/"data"/f"{r['seed']}.packed.h5"))
                seed += workers
                write(folder/"progress.json",dict(accepted=len(episodes),target=n,next_seed=seed,bins=counts))
            freeze(group,n,sources,episodes)


if __name__ == "__main__":
    group = sys.argv[1]
    if group == "regrasp-first":
        regrasp(first_only=True)
    elif group == "regrasp":
        regrasp()
    elif group in ("standard","centered"):
        regular(group)
    else:
        raise ValueError(group)
