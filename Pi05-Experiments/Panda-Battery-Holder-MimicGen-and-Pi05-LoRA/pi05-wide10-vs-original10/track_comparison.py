"""Mirror the new ten-demo run to the team's W&B project using its own run ID."""
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import wandb


def main(root, remote):
    run_id = "panda-holder-pi05-wide10-r32-s777-2k-eval50-20261205"
    with wandb.init(entity="gist-infonet", project="xenoarm-proposal", id=run_id, resume="allow",
                    name="Panda holder | 10 wide-layout scripted demos | PI0.5 rank 32 | 50 matched trials",
                    dir=str(root), config=dict(model="lerobot/pi05_base", demos=10, augmented=0, frames=6049,
                    rank=32, lora_alpha=32, train_seed=777, batch=8, updates=2000, eval_seeds="0-49",
                    chunk_size=50, replan=10, horizon=800)) as run:
        (root / "wandb_url.txt").write_text(run.url + "\n")
        run.define_metric("train/*", step_metric="train/updates")
        last = int(run.summary.get("train/updates", 0))
        while True:
            snapshot = subprocess.run(["/mnt/c/Windows/System32/OpenSSH/ssh.exe", "-q", "-T", "-o", "BatchMode=yes",
                    "-o", "ConnectTimeout=10", os.environ["HPC_SSH_HOST"], "cat " + remote + "/history.jsonl"],
                    capture_output=True, text=True)
            if snapshot.returncode == 0:
                for line in snapshot.stdout.splitlines():
                    row = json.loads(line)
                    if row["step"] > last:
                        last = row["step"]
                        run.log({"train/updates": last, "train/loss": row["loss"],
                                 "train/seconds": row["training_seconds"], "train/peak_gib": row["peak_allocated_gib"]})
            if (root / "paired_summary.json").is_file() and len(list((root / "videos").glob("*.mp4"))) == 50:
                summary = json.loads((root / "paired_summary.json").read_text())
                with (root / "paired_eval50.csv").open() as f:
                    rows = list(csv.DictReader(f))
                table = wandb.Table(columns=["seed", "old grasp", "new grasp", "old lift", "new lift",
                                            "old place", "new place", "external & wrist"])
                for row in rows:
                    values = [row[p+"_"+k]=="True" for k in ("grasped","lifted","placed") for p in ("old","new")]
                    table.add_data(int(row["seed"]), *values, wandb.Video(str(root / row["new_video"]), format="mp4"))
                run.log({"eval/rollouts": table})
                for key, stats in summary["metrics"].items():
                    for metric in ("old", "new", "change_percentage_points"):
                        run.summary[f"eval/{key}_{metric}"] = stats[metric]
                run.summary["eval/episodes"] = 50
                break
            time.sleep(45)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
