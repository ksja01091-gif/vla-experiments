"""Closed-loop holder evaluation using the same task and thresholds as bc10_eval.py."""
import json
import multiprocessing
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
from xenoarm.envs.robosuite_multi import RobosuiteMultiRobotEnv
from failure_stages import HolderTrace


def rollout(seed):
    root = Path.cwd()
    addr = (root / "socket.txt").read_text()
    env = RobosuiteMultiRobotEnv(dict(robot="panda", task="pick_place_battery_holder_two_tables",
                                      resolution=128, cameras=True))
    video = root / "videos" / f"seed-{seed:02d}.mp4"
    writer = None
    try:
        obs = env.reset(seed)
        start = env.object_position("batteryholder").copy()
        rotation = env.raw.sim.data.get_body_xmat(env.raw.objects[0].root_body).reshape(3, 3)
        start_yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        trace = HolderTrace(env.raw)
        writer = subprocess.Popen(["ffmpeg","-nostdin","-loglevel","error","-y","-f","rawvideo",
                                   "-pix_fmt","rgb24","-s","256x128","-r","4","-i","-","-filter_threads","1",
                                   "-c:v","libx264","-threads","1","-pix_fmt","yuv420p",str(video)],stdin=subprocess.PIPE)
        held_once = lifted = placed = False
        streak = 0
        for t in range(800):
            if t % 5 == 0:
                ext, wrist = [env.camera_image(k) for k in ("agentview", "robot0_eye_in_hand")]
                writer.stdin.write(np.concatenate([ext[::-1,::-1], wrist[::-1,::-1]], axis=1).tobytes())
            if t % 10 == 0:
                state = np.r_[obs["robot0_joint_pos"], obs["robot0_gripper_qpos"]].astype("f4")
                with Client(addr, family="AF_UNIX") as conn:
                    conn.send(dict(external=ext, wrist=wrist, state=state, seed=seed, t=t))
                    if not conn.poll(240):
                        raise TimeoutError("PI05 inference timed out")
                    actions = conn.recv()
                assert actions.shape == (10,7)
            env.step(actions[t % 10])
            obs = env.observe()
            raw = env.raw
            held = bool(raw._check_grasp(raw.robots[0].gripper, raw.objects[0]))
            held_once |= held
            high = env.object_position("batteryholder")[2] - start[2] >= .04
            streak = streak + 1 if held and high else 0
            lifted |= streak >= 3
            placed = bool(lifted and env.success({"kind": "native"}))
            trace.observe(env.object_position("batteryholder"), held, lifted, actions[t % 10])
            if placed:
                break
        return dict(seed=seed, steps=t+1, start_xyz=start.tolist(), start_yaw=start_yaw, grasped=held_once, lifted=bool(lifted),
                    placed=placed, success=placed, video=str(video.relative_to(root)),
                    diagnosis=trace.finish(seed, placed, root))
    finally:
        env.close()
        if writer is not None:
            writer.stdin.close()
            if writer.wait() != 0:
                raise RuntimeError("video encoding failed")


if __name__ == "__main__":
    root = Path.cwd()
    for folder in ("videos", "episodes"):
        (root / folder).mkdir(exist_ok=True)
    rows = {int(f.stem): json.loads(f.read_text()) for f in (root / "episodes").glob("*.json")}
    begin = time.monotonic()
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(rollout, seed) for seed in range(50) if seed not in rows]
        for future in as_completed(futures):
            row = future.result()
            seed = row["seed"]
            tmp = root / "episodes" / f"{seed}.tmp"
            tmp.write_text(json.dumps(row))
            tmp.replace(tmp.with_suffix(".json"))
            rows[seed] = row
            print(f'{len(rows)}/50 seed={seed} grasp={row["grasped"]} lift={row["lifted"]} place={row["placed"]}',flush=True)
    assert set(rows) == set(range(50))
    result = {k: sum(r[k] for r in rows.values()) for k in ("grasped","lifted","placed","success")}
    result.update(episodes=50, success_pct=2*result["placed"], eval_seeds=list(range(50)),
                  evaluation_seconds_this_invocation=time.monotonic()-begin)
    (root / "results.json").write_text(json.dumps(result, indent=2))
    print("FINAL", result, flush=True)
