"""Test the image recorder end to end on a pilot placement; never add it to training."""
from pathlib import Path
import tempfile
import time

import h5py
import numpy as np
from augment_one_verified import record
from pilot import ROOT, initialize, seed_constructor, trial

initialize()
seed = 61000
tic = time.monotonic()
row, actions, initial, end = trial(seed, "reselect")
assert row["success"]
seed_constructor(seed)
with tempfile.TemporaryDirectory(dir=ROOT) as directory:
    file = Path(directory)/"example.h5"
    record(file,{**row,"source_indices":row["indices"]},actions,initial,end)
    with h5py.File(file) as h:
        assert h.attrs["replay_lifted"] and h.attrs["replay_placed"]
        assert h["actions"].shape == (row["steps"],7)
        for key in ("agentview","robot0_eye_in_hand"):
            assert h["observations"][key].shape == (row["steps"],128,128,3)
        assert np.abs(actions).max() <= 1.0001
    print("REPLAY VERIFIED",row["steps"],"steps",round(file.stat().st_size/2**20,1),"MiB",
          round(time.monotonic()-tic,1),"seconds",flush=True)
