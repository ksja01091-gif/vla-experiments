"""Run the existing PI05 trainer and paired MuJoCo evaluator on one frozen split."""
import contextlib
import fcntl
import hashlib
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

from common import EXT, PLAN, PROJECT, REFERENCE, ROOT, read, write

sys.path.insert(0, str(EXT))
from rgb_store import CAMERAS, decode

FIELDS = ("external", "wrist", "state", "action", "end", "sampled")
METRICS = ("grasped", "lifted", "placed")


def image_cache(rows, cache, count):
    images = {k: np.lib.format.open_memmap(cache/f"{k}.npy", mode="w+", dtype="u1",
              shape=(count,128,128,3)) for k in ("external","wrist")}
    at = 0
    for row in rows:
        lo, hi = row["start"], row["steps"]
        with h5py.File(row["images"]) as h:
            obs = h[row["group"]] if row["group"] else h
            for key, cam in zip(images, CAMERAS):
                frames = decode(h["rgb_lossless"][cam],hi)[lo:hi] if "rgb_lossless" in h else obs[cam][lo:hi]
                assert frames.shape == (hi-lo,128,128,3) and frames.dtype == np.uint8
                images[key][at:at+len(frames)] = frames
        at += hi-lo
    assert at == count
    for array in images.values():
        array.flush()


def prepare(rows, cache, out, group, n):
    count = sum(r["steps"]-r["start"] for r in rows)
    if shutil.disk_usage(cache).free < count*2*128*128*3 + 2**30:
        raise RuntimeError(f"Insufficient temporary memory for {count} recorded frames")
    if group == "standard" and n == 100:
        stats = read(REFERENCE/"train_stats.json")
        assert stats["seeds"] == [r["seed"] for r in rows]
        assert len(np.load(REFERENCE/"end.npy", mmap_mode="r")) == count
        return {name: (REFERENCE/f"{name}.npy").resolve(strict=True) for name in FIELDS}, stats
    end, states, actions = [], [], []
    offset = 0
    for r in rows:
        lo, hi = r["start"], r["steps"]
        path = Path(r["actions"])
        with (np.load(path, allow_pickle=False) if path.suffix==".npz" else h5py.File(path)) as h:
            action = h["actions"][lo:hi].astype("f4")
            if path.suffix != ".npz":
                assert h.attrs["replay_lifted"] and h.attrs["replay_placed"]
                if "bc_target_mask" in h:
                    np.testing.assert_array_equal(h["bc_target_mask"][:], np.arange(hi)>=lo)
        with h5py.File(r["images"]) as h:
            obs = h[r["group"]] if r["group"] else h
            state = np.column_stack((obs["joint_pos"][lo:hi],obs["gripper_qpos"][lo:hi])).astype("f4")
        assert state.shape==(hi-lo,9) and action.shape==(hi-lo,7)
        assert np.isfinite(state).all() and np.isfinite(action).all()
        offset += hi-lo
        end.append(np.full(hi-lo, offset-1, dtype=np.int64))
        states.append(state)
        actions.append(action)
    stats = dict(frames=count, original=PLAN["experiments"][group]["source_count"],
                 augmented=n, seeds=[r["seed"] for r in rows])
    for k, values in (("state", states),("action",actions),("end",end)):
        arr = np.concatenate(values)
        np.save(out/f"{k}.npy", arr)
        if k!="end":
            stats[k] = [arr.min(axis=0).tolist(),arr.max(axis=0).tolist()]
    np.save(out/"sampled.npy",np.arange(count))
    image_cache(rows,cache,count)
    return {k:(cache if k in ("external","wrist") else out)/f"{k}.npy" for k in FIELDS}, stats


def link(path, target):
    if path.is_symlink() and path.readlink() != target:
        path.unlink()
    if not path.exists():
        path.symlink_to(target)


def verify(stage):
    cases = []
    for s in range(50):
        row = read(stage/"episodes"/f"{s}.json")
        reference = read(REFERENCE/"episodes"/f"{s}.json")
        assert row["seed"] == s and row["steps"] <= 800
        np.testing.assert_allclose(row["start_xyz"],reference["start_xyz"],atol=1e-7,rtol=0)
        assert abs(np.angle(np.exp(1j*(row["start_yaw"]-reference["start_yaw"])))) < 1e-6
        video = stage/row["video"]
        frames = subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
             "-show_entries","stream=nb_frames","-of","csv=p=0",str(video)],text=True)
        assert int(frames)==(row["steps"]+4)//5
        cases.append(row)
    counts = {m:sum(bool(r[m]) for r in cases) for m in METRICS}
    result = read(stage/"results.json")
    assert all(result[m]==c for m,c in counts.items())
    return counts


def eval_stage(stage, policy_env):
    if (stage/"results.json").exists():
        return
    socketfile = stage/"socket.txt"
    socketfile.unlink(missing_ok=True)
    with (stage/"server.log").open("a") as log:
        proc = subprocess.Popen([os.environ["TRAINER"],"-u","policy.py","serve"],cwd=stage,env=policy_env,
                                stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(300):
                if socketfile.exists() and Path(socketfile.read_text()).is_socket():
                    break
                if proc.poll() is not None:
                    raise RuntimeError(f"Policy server exited; see {log.name}")
                time.sleep(2)
            else:
                raise TimeoutError("Policy server did not open its socket")
            subprocess.run([sys.executable,"-u",str(REFERENCE/"pi05_10_eval.py")],cwd=stage, check=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def run(group, n):
    data = ROOT/group/f"split-{n}.json"
    rows = read(data)
    checkpoints = PLAN["experiments"][group]["checkpoints"]
    job = ROOT/group/f"aug{n}"
    job.mkdir(exist_ok=True)
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    old = (REFERENCE/"pi05_10_policy.py").read_bytes()
    assert hashlib.sha256(old).hexdigest()=="ec2ada186ae9624355084c1bcdc7eebfc2fe3afbcf2281ba4177fb6d803ca12a"
    source = old.decode()
    assert source.count("STEPS = 50000\n")==1
    assert "SEED = 777" in source and "BATCH = 8" in source and "r=32" in source
    gpu_lock = PROJECT/"panda_can_scripted_molmoact2_20261126/run-gpu.lock"
    with gpu_lock.open("a") as lock, contextlib.ExitStack() as temp:
        fcntl.flock(lock,fcntl.LOCK_EX)
        cache = Path(temp.enter_context(tempfile.TemporaryDirectory(prefix="panda-pi05-",dir="/dev/shm")))
        arrays,stats = prepare(rows,cache,job,group,n)
        previous = None
        original100 = group=="standard" and n==100
        for steps in checkpoints:
            stage = job/f"step{steps}"
            stage.mkdir(exist_ok=True)
            if (stage/"verified.json").exists():
                assert read(stage/"verified.json")["split_sha256"]==digest
                previous = stage
                continue
            if original100 and steps==50000:
                assert read(REFERENCE/"training.json")["step"]==50000
                counts = verify(REFERENCE)
                write(stage/"verified.json", dict(step=steps,split_sha256=digest,reused=str(REFERENCE),**counts))
                previous = stage
                continue
            for k,p in arrays.items():
                link(stage/f"{k}.npy",p)
            for k in ("base","deps"):
                link(stage/k,(REFERENCE/k).resolve(strict=True))
            write(stage/"train_stats.json",stats)
            (stage/"policy.py").write_text(source.replace("STEPS = 50000\n", f"STEPS = {steps}\n"))
            env = {**os.environ,"PYTHONPATH":str(stage/"deps")}
            resume = stage/"train-resume.pt"
            start = REFERENCE.parent/"step8000" if original100 and steps==10000 else previous
            if start is not None and not resume.exists():
                assert read(start/"training.json")["step"] < steps
                assert read(start/"train_stats.json")==stats
                os.link(start/"train-resume.pt",resume)
            print(group,n,steps,"TRAIN",flush=True)
            if not (stage/"training.json").exists():
                with (stage/"train.log").open("a") as log:
                    subprocess.run([os.environ["TRAINER"],"-u","policy.py","train"],cwd=stage,env=env,
                                   stdout=log,stderr=subprocess.STDOUT,check=True)
            assert read(stage/"training.json")["step"]==steps
            print(group,n,steps,"EVAL 50",flush=True)
            eval_stage(stage,env)
            counts = verify(stage)
            write(stage/"verified.json",dict(step=steps,split_sha256=digest,**counts))
            previous = stage
    write(job/"complete.json", {s:read(job/f"step{s}/verified.json") for s in checkpoints})


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]))
