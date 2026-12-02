"""Measure closed-loop pick and placement success on 50 reserved seeds."""
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from xenoarm.envs.robosuite_multi import RobosuiteMultiRobotEnv


def init_worker(root):
    global policy, directory
    directory = root
    torch.set_num_threads(1)
    policy = torch.jit.load(str(root / "policy.ts"), map_location="cpu").eval()


@torch.inference_mode()
def rollout(seed):
    env = RobosuiteMultiRobotEnv(dict(robot="panda", task="pick_place_battery_holder_two_tables",
                                      resolution=128, cameras=True))
    writer = None
    try:
        obs = env.reset(seed)
        torch.manual_seed(777000 + seed)
        start = env.object_position("batteryholder").copy()
        held_once, lifted, placed = False, False, False
        streak = 0
        video = directory / "videos" / f"seed-{seed:02d}.mp4"
        writer = subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
                                   "-pix_fmt", "rgb24", "-s", "256x128", "-r", "4", "-i", "-",
                                   "-filter_threads", "1", "-c:v", "libx264", "-threads", "1",
                                   "-pix_fmt", "yuv420p", str(video)], stdin=subprocess.PIPE)
        for t in range(800):
            if t % 10 == 0:
                h = torch.zeros(2, 1, 400)
                c = torch.zeros_like(h)
            frames, inputs = [], []
            for name in ("agentview", "robot0_eye_in_hand"):
                frame = env.camera_image(name)
                frames.append(frame)
                sample = np.ascontiguousarray(frame[::2, ::2].transpose(2, 0, 1))
                inputs.append(torch.from_numpy(sample).unsqueeze(0).float().div_(255.))
            if t % 5 == 0:
                writer.stdin.write(np.concatenate([f[::-1, ::-1] for f in frames], axis=1).tobytes())
            arm = np.r_[obs["robot0_joint_pos"], obs["robot0_gripper_qpos"]].astype("f4")
            action, h, c = policy(*inputs, torch.from_numpy(arm)[None], h, c)
            env.step(action[0].numpy())
            obs = env.observe()
            raw = env.raw
            held = bool(raw._check_grasp(raw.robots[0].gripper, raw.objects[0]))
            held_once |= held
            high = env.object_position("batteryholder")[2] - start[2] >= .04
            streak = streak + 1 if held and high else 0
            lifted |= streak >= 3
            placed = bool(lifted and env.success({"kind": "native"}))
            if placed:
                break
        row = dict(seed=seed, steps=t+1, start_xyz=start.tolist(), grasped=held_once, lifted=bool(lifted),
                   placed=placed, success=placed, video=str(video.relative_to(directory)))
    finally:
        env.close()
        if writer is not None:
            writer.stdin.close()
            if writer.wait() != 0:
                raise RuntimeError("Video encoding failed")
    return row


def main(root):
    begin = time.monotonic()
    (root / "videos").mkdir(exist_ok=True)
    (root / "episodes").mkdir(exist_ok=True)
    existing = {int(p.stem): json.loads(p.read_text()) for p in (root / "episodes").glob("*.json")}
    workers = int(os.environ.get("BC10_EVAL_WORKERS", "8"))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker, initargs=(root,)) as pool:
        futures = [pool.submit(rollout, seed) for seed in range(50) if seed not in existing]
        for future in as_completed(futures):
            row = future.result()
            seed = row["seed"]
            (root / "episodes" / f"{seed}.json").write_text(json.dumps(row))
            existing[seed] = row
            print(f'eval {len(existing)}/50 seed={seed} grasp={row["grasped"]} lift={row["lifted"]} place={row["placed"]}', flush=True)
    assert set(existing) == set(range(50))
    result = {"eval_seeds": list(range(50)), "episodes": 50, "max_steps": 800,
              "evaluation_seconds_this_invocation": time.monotonic()-begin}
    for key in ("grasped", "lifted", "placed", "success"):
        result[key] = sum(r[key] for r in existing.values())
    result["success_pct"] = 2 * result["success"]
    (root / "results.json").write_text(json.dumps(result, indent=2))
    print("FINAL", json.dumps(result), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
