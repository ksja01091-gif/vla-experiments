"""Publish the HPC audit snapshots mirrored by track_protocol.py to the team project."""
import fcntl
import json
import sys
import time
from pathlib import Path

import wandb


def publish(mirror):
    folder = mirror / "assessment"
    group = "panda-holder-mimicgen-paired-20261203"
    with (mirror / "audit-sync.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with wandb.init(entity="gist-infonet", project="xenoarm-proposal", group=group,
                        id=group+"-audit", resume="allow", dir=str(mirror),
                        name="Panda battery holder | training data, evaluation poses and failure stages") as run:
            (mirror / "wandb-audit.url").write_text(run.url)
            previous_metrics = None
            previous_files = None
            while True:
                audit = json.loads((folder/"audit.json").read_text())
                metrics = {}
                completed = []
                for name, counts in audit["failures"].items():
                    count = sum(counts.values())
                    if count == 50:
                        completed.append(name)
                    metrics.update({name+"/"+stage: value for stage, value in counts.items()})
                for size, data in audit["datasets"].items():
                    metrics[size+"/no_close_poses"] = len(data["no_close_seeds"])
                    if "equivalent_epochs" in data:
                        metrics[size+"/equivalent_epochs"] = data["equivalent_epochs"]
                matched = folder/"aug200_r32_replay_match.json"
                files = (list(audit["datasets"]), completed, matched.exists(),
                         [s for s,d in audit["datasets"].items() if "frames" in d],
                         "common_no_close_seeds" in audit)
                if metrics != previous_metrics:
                    run.log(metrics)
                    previous_metrics = metrics
                if files != previous_files:
                    artifact = wandb.Artifact("panda-holder-pi05-data-evaluation-audit", type="evaluation")
                    for p in (folder/"audit.json", folder/"poses.json", folder/"trace_control.json", matched):
                        if p.is_file():
                            artifact.add_file(str(p), name=p.name)
                    run.log_artifact(artifact).wait()
                    previous_files = files
                    print("Recorded audit for", files[:2], flush=True)
                if len(completed) == 11 and matched.exists() and len(audit["datasets"]) == 4:
                    break
                time.sleep(90)


if __name__ == "__main__":
    publish(Path(sys.argv[1]).resolve())
