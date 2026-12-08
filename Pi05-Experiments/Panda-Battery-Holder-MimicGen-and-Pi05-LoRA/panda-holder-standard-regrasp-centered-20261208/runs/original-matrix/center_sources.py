"""Record a matched ten-source condition with fingertip alignment before closure."""
import hashlib
import importlib.util
import shutil
import sys

import numpy as np

from common import ROOT, WIDE, read, write

sys.path.insert(0, str(WIDE))
import run_wide10 as wide
import holder_source_set as batch
from generate import prepare_source


def main():
    root = ROOT / "centered"
    for folder in ("candidates", "dataset/rgb", "dataset/sources", "source_checks"):
        (root/folder).mkdir(parents=True, exist_ok=True)
    motion = (WIDE/"diverse_motion.py").read_text()
    anchor = '    history["before_closing_pad_m"] = center().tolist()'
    assert motion.count(anchor) == 1
    servo = '''    # Use measured pad midpoint and current holder position before issuing close.
    close_target = pickup.copy()
    for refinement in range(12):
        close_target[:2] = sim.data.body_xpos[holder_id][:2] + offset_x * holder_rotation[:2, 0]
        error = close_target - center()
        if np.linalg.norm(error) < .0025:
            break
        move(close_target + .8 * error, -1, 12, .20)
    pickup = close_target.copy()
'''
    path = root/"centered_motion.py"
    path.write_text(motion.replace(anchor, servo+anchor))
    spec = importlib.util.spec_from_file_location("centered_motion", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = []
    for original in read(WIDE/"dataset/manifest.json")["episodes"]:
        seed = original["seed"]
        report = root/"source_checks"/f"{seed}.json"
        if not report.exists():
            env = mod.RobosuiteMultiRobotEnv({**mod.ENV, "cameras":False})
            try:
                wide.configure(env, original["yaw_deg"], original["xy_offset_m"])
                record, trace = mod.single_demo(env, seed, original["pad_height_m"],
                                                original["grasp_offset_m"], original["route"])
            finally:
                env.close()
            np.testing.assert_allclose(record["object_start_m"], original["object_start_m"], atol=1e-7, rtol=0)
            err = np.linalg.norm(np.subtract(record["before_closing_pad_m"], record["before_closing_target_m"]))
            if not (record["placed"] and record["after_closing_held"] and record["grasped_and_lifted"] and err < .004):
                raise ValueError(f"Matched source {seed} needs review: placed={record['placed']}, center error={err:.4f} m")
            np.savez_compressed(root/"candidates"/f"seed-{seed}.npz", **trace)
            batch.setup(root, True)
            try:
                wide.configure(batch.env, original["yaw_deg"], original["xy_offset_m"])
                record = batch.replay(record)
            finally:
                batch.env.close()
            record.update(midpoint_error_m=float(err), yaw_deg=original["yaw_deg"],
                          xy_offset_m=original["xy_offset_m"], slot=original["slot"])
            write(report, record)
        rows.append(read(report))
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
