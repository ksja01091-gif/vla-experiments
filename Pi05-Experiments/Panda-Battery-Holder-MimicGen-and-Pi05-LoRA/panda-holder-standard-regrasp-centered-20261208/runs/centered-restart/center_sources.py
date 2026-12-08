"""Record a matched ten-source condition with fingertip alignment before closure."""
import hashlib
import importlib.util
import sys

import numpy as np

from common import ROOT, WIDE, read, write

sys.path.insert(0, str(WIDE))
import run_wide10 as wide
import holder_source_set as batch
from generate import prepare_source


MAX_CENTER_ERROR_M = .004


def aligned_rollout(mod, original):
    seed = original["seed"]
    attempts = ((.006, 1.), (.012, 1.), (0., 1.), (.006, .5), (.012, .5), (.018, .5))
    for clearance_m, offset_scale in attempts:
        mod.CENTER_GAIN = .65
        height = original["pad_height_m"] + clearance_m
        offset = original["grasp_offset_m"] * offset_scale
        env = mod.RobosuiteMultiRobotEnv({**mod.ENV, "cameras": False})
        try:
            wide.configure(env, original["yaw_deg"], original["xy_offset_m"])
            record, trace = mod.single_demo(env, seed, height, offset, original["route"])
        finally:
            env.close()
        np.testing.assert_allclose(record["object_start_m"], original["object_start_m"], atol=1e-7, rtol=0)
        delta = np.subtract(record["before_closing_pad_m"], record["before_closing_target_m"])
        err = float(np.linalg.norm(delta))
        print(f"source {seed}: height={1000*height:.1f} mm, offset={1000*offset:.1f} mm, "
              f"placed={record['placed']}, center error={1000*err:.2f} mm, xyz={(1000*delta).round(2).tolist()}", flush=True)
        if record["placed"] and record["after_closing_held"] and record["grasped_and_lifted"] and err < MAX_CENTER_ERROR_M:
            record.update(midpoint_error_m=err, alignment_gain=mod.CENTER_GAIN, pad_height_m=height,
                          grasp_offset_m=offset,
                          alignment_method="cumulative midpoint feedback")
            return record, trace
    raise ValueError(f"Matched source {seed} needs review after midpoint correction")


def main():
    root = ROOT / "centered"
    for folder in ("candidates", "dataset/rgb", "dataset/sources", "source_checks"):
        (root/folder).mkdir(parents=True, exist_ok=True)
    motion = (WIDE/"diverse_motion.py").read_text()
    anchor = '    history["before_closing_pad_m"] = center().tolist()'
    assert motion.count(anchor) == 1
    closure = '    move(pickup, 1, 45)'
    assert motion.count(closure) == 1
    servo = '''    # Accumulate pad midpoint corrections against residual controller bias.
    close_target = pickup.copy()
    correction = np.zeros(3)
    for refinement in range(24):
        close_target[:2] = sim.data.body_xpos[holder_id][:2] + offset_x * holder_rotation[:2, 0]
        error = close_target - center()
        if np.linalg.norm(error) < .0025:
            break
        correction = np.clip(correction + CENTER_GAIN * np.clip(error, -.006, .006), -.018, .018)
        move(close_target + correction, -1, 16, .15)
    pickup = close_target.copy()
'''
    path = root/"centered_motion.py"
    path.write_text(motion.replace(anchor, servo+anchor).replace(closure, '    move(pickup + correction, 1, 45)'))
    spec = importlib.util.spec_from_file_location("centered_motion", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = []
    for original in read(WIDE/"dataset/manifest.json")["episodes"]:
        seed = original["seed"]
        report = root/"source_checks"/f"{seed}.json"
        if not report.exists():
            record, trace = aligned_rollout(mod, original)
            np.savez_compressed(root/"candidates"/f"seed-{seed}.npz", **trace)
            batch.setup(root, True)
            try:
                wide.configure(batch.env, original["yaw_deg"], original["xy_offset_m"])
                record = batch.replay(record)
            finally:
                batch.env.close()
            record.update(yaw_deg=original["yaw_deg"], xy_offset_m=original["xy_offset_m"], slot=original["slot"])
            write(report, record)
        verified = read(report)
        assert verified["midpoint_error_m"] < MAX_CENTER_ERROR_M and verified["replay_lift"] and verified["replay_place"]
        rows.append(verified)
        print(f"source replay verified: {len(rows)}/10, seed={seed}", flush=True)
    target = root/"dataset/mimicgen_sources.hdf5"
    if not target.exists():
        tmp = target.with_suffix(".building")
        if tmp.exists():
            tmp.unlink()
        assert prepare_source(root/"dataset/sources", tmp) == len(rows)
        tmp.replace(target)
    write(root/"dataset/manifest.json", dict(episodes=rows, scripted=True, paired_to=str(WIDE),
          observer="simulated finger pad midpoint during source generation only",
          source_code_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))


if __name__ == "__main__":
    main()
