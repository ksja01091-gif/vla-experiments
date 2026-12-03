"""Publish the matched evaluation and indexed baseline videos to the lab W&B project."""
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

import wandb


def sync(source, destination, extra=()):
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "--blocking-io", "--timeout=90", "-rt", "--delay-updates", *extra,
                    source, str(destination) + "/"], check=True)


def follow(source, mirror):
    assessment = mirror / "assessment"
    project = "gist-infonet/xenoarm-proposal"
    group = "panda-holder-mimicgen-paired-20261203"
    with wandb.init(entity=project.split("/")[0], project=project.split("/")[1], group=group,
                    id=group+"-protocol", resume="allow", name="Panda battery holder | Base / original 10 / MimicGen learning curve",
                    dir=str(mirror)) as run:
        (mirror / "wandb-protocol.url").write_text(run.url)
        last = None
        while True:
            sync(source+"/assessment/", assessment, ["--include=*.json","--exclude=*"])
            report = json.loads((assessment/"report.json").read_text())
            if report["time_utc"] != last:
                metrics = {"generation/"+k:v for k,v in report["generation"].items()}
                for label, model in report["models"].items():
                    if label.startswith("aug") and model["status"] == "complete":
                        folder = f"pi05_aug{model['generated']}_rank{model['rank']}"
                        dest = mirror / folder
                        done = dest / ".protocol-mirrored"
                        if not done.exists():
                            sync(source+"/"+folder+"/", dest, [
                                "--include=/videos/", "--include=/videos/*.mp4", "--include=/episodes/",
                                "--include=/episodes/*.json", "--include=/history.jsonl", "--include=/results.json",
                                "--include=/eval50.csv", "--include=/verified_summary.json", "--exclude=*"])
                            if (dest/"verified_summary.json").is_file():
                                assert len(list((dest/"videos").glob("*.mp4"))) == 50
                                done.touch()
                    for name in ("full","unseen","no_close"):
                        for stat, val in model[name].items():
                            if val is not None:
                                metrics[f"{label}/{name}_{stat}"] = val
                    marker = mirror/f".protocol-videos-{label}"
                    if model["status"] != "complete" or marker.exists() or label.startswith("aug"):
                        continue
                    folders = {"base":source+"/pi05_base", "original10_r32":source.rsplit("/",1)[0]+"/holder_pi05_10demo",
                               "original10_r64":source.rsplit("/",1)[0]+"/holder_pi05_10demo_rank64"}
                    dest = mirror/label
                    sync(folders[label]+"/videos/", dest/"videos", ["--include=*.mp4","--exclude=*"])
                    rows = json.loads((assessment/f"{label}_videos.json").read_text())
                    assert len(rows) == 50
                    table = wandb.Table(columns=["seed","full_task","grasp","lift","no_close_training_pose","video"])
                    for row in rows:
                        table.add_data(row["seed"], "success" if row["placed"] else "failure", row["grasped"],
                                       row["lifted"], row["no_close_training_layout"],
                                       wandb.Video(str(dest/row["video"]), format="mp4"))
                    run.log({label+"/videos":table})
                    marker.touch()
                run.log(metrics)
                run.summary["snapshot_utc"] = report["time_utc"]
                last = report["time_utc"]
            if all(m["status"] == "complete" for m in report["models"].values()):
                break
            time.sleep(90)


if __name__ == "__main__":
    source, directory = sys.argv[1:]
    mirror = Path(directory).resolve()
    with (mirror/"protocol-sync.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                follow(source, mirror)
            except subprocess.CalledProcessError as exc:
                print("Transfer failed, retrying in 60 seconds", exc.returncode, flush=True)
                time.sleep(60)
                continue
            break
