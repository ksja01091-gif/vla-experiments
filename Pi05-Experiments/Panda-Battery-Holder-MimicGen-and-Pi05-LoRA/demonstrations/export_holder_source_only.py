from pathlib import Path
import json
import sys
import csv
import h5py
import numpy as np
from generate import prepare_source


root = Path(sys.argv[1])
rows = json.loads((root / "selected.json").read_text())
checks = json.loads((root / "fresh_replay.json").read_text())
assert len(checks) == len(rows) == 10
out = root / "Panda_Holder_10_MimicGen_Sources.hdf5"
assert prepare_source(root / "candidates", out) == 10
with h5py.File(out, "r+") as h, (root / "verified_episodes.csv").open("w", newline="") as f:
    h.attrs["source_type"] = "scripted_simulator_expert"
    h.attrs["human_teleoperated"] = False
    h.attrs["control_hz"] = 20
    h.attrs["task"] = "pick_place_battery_holder_two_tables"
    w = csv.writer(f)
    w.writerow(["episode","seed","world_start_x_m","world_start_y_m","world_start_z_m","steps","replay_lifted","replay_placed"])
    for i, (row, chk) in enumerate(zip(rows, checks)):
        assert row["seed"] == chk["seed"] and chk["lifted"] and chk["placed"] and chk["max_diff"] < 1e-5
        g = h[f"data/demo_{i}"]
        with np.load(root/"candidates"/g.attrs["source_file"]) as src:
            assert len(g["actions"]) == row["steps"]
            g.create_dataset("states", data=src["states"], compression="gzip")
        g.attrs["seed"] = row["seed"]
        g.attrs["initial_position_world_m"] = row["object_start_m"]
        g.attrs["replay_lifted"] = True
        g.attrs["replay_placed"] = True
        w.writerow([i+1, row["seed"], *row["object_start_m"], row["steps"], True, True])
print(out, sum(r["steps"] for r in rows))
