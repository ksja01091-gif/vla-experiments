"""Report diagnostic reruns separately and distinguish visually matched trajectories."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def pixel_hash(file):
    # Compare every stored camera frame, without relying on MP4 container metadata.
    return subprocess.check_output(["ffmpeg","-v","error","-threads","1","-i",str(file),
                                    "-map","0:v:0","-pix_fmt","rgb24","-threads","1",
                                    "-f","hash","-hash","sha256","-"],text=True).strip()


def main(source, replay):
    rows = []
    for seed in range(50):
        a,b = [json.loads((p/"episodes"/f"{seed}.json").read_text()) for p in (source,replay)]
        np.testing.assert_allclose(a["start_xyz"],b["start_xyz"],rtol=0,atol=1e-7)
        flags = all(a[k] == b[k] for k in ("seed","steps","grasped","lifted","placed"))
        same_video = pixel_hash(source/a["video"]) == pixel_hash(replay/b["video"])
        rows.append(dict(seed=seed, same_outcomes=flags, same_video=same_video,
                         diagnosis=b["diagnosis"]["stage"], matched=flags and same_video))
    result = dict(replay_stage_counts=dict(Counter(r["diagnosis"] for r in rows)),
                  matched_stage_counts=dict(Counter(r["diagnosis"] for r in rows if r["matched"])),
                  matched_count=sum(r["matched"] for r in rows),episodes=rows)
    dst = replay/"matched_diagnoses.json"
    tmp=dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(dst)
    print("Original-video and outcome matches:",result["matched_count"],"/ 50",flush=True)


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
