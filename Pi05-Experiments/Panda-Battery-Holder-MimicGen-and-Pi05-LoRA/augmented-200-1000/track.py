"""Stream actual pilot, collection, training and simulation progress to the lab project."""
import json
import sys
import time
from pathlib import Path

import wandb

root = Path(__file__).resolve().parent
group = "panda-holder-mimicgen-paired-20261203"


def load(path):
    return json.loads(path.read_text())


def start(suffix, title, **config):
    marker = root / f"wandb-{suffix}.url"
    run = wandb.init(entity="gist-infonet",project="xenoarm-proposal",group=group,
        id=f"{group}-{suffix}",resume="allow",name=title,config=config,dir=str(root))
    if run.url:
        marker.write_text(run.url)
    print(run.url,flush=True)
    return run


def generation():
    with start("generation","Panda holder | MimicGen | 200 / 500 / 700 / 1000",
               scripted_sources=10, pilot_seeds="61000–61049", target_verified=1000) as run:
        last = None
        while True:
            metrics = {}
            for m in ("same","reselect"):
                rows = [load(p) for p in (root/"pilot_matched").glob(f"*-{m}.json")]
                metrics.update({f"pilot/{m}_{k}":sum(r[k] for r in rows)
                                for k in ("grasped","lifted","success")})
                metrics[f"pilot/{m}_completed"] = len(rows)
            if (root/"pilot_results.json").exists():
                run.summary["selected_method"] = load(root/"pilot_results.json")["selected"]
            if (root/"progress.json").exists():
                p = load(root/"progress.json")
                metrics.update({f"collection/{k}":p[k] for k in ("verified","attempts","target")})
            if metrics != last:
                run.log(metrics)
                last = metrics
            if (root/"dataset1000.json").exists():
                run.summary["verified_collection"] = len(load(root/"dataset1000.json")["seeds"])
                return
            time.sleep(25)


def policy(n,rank, training_only=False):
    folder = root/f"pi05_aug{n}_rank{rank}"
    while not (folder/"history.jsonl").exists():
        time.sleep(25)
    with start(f"aug{n}-r{rank}",f"Panda holder | π0.5 LoRA r{rank} | 10 original + {n} MimicGen | eval 50",
               generated=n,scripted_sources=10,rank=rank,seed=777,updates=2000,batch=8,eval_seeds="0–49") as run:
        step = int(run.summary.get("train/updates",0))
        run.define_metric("train/*",step_metric="train/updates")
        previous = 0
        while True:
            for line in (folder/"history.jsonl").read_text().splitlines():
                if not line.endswith("}"):
                    continue
                row = json.loads(line)
                if row["step"] > step:
                    step = row["step"]
                    run.log({"train/updates":step,"train/loss":row["loss"],"train/seconds":row["training_seconds"],
                             "train/peak_gib":row["peak_allocated_gib"]})
            if training_only and step >= 2000:
                return
            rows = sorted((load(p) for p in (folder/"episodes").glob("*.json")),key=lambda row:row["seed"])
            if len(rows) != previous:
                run.log({"eval/completed":len(rows),**{f"eval/{k}":sum(r[k] for r in rows)
                        for k in ("grasped","lifted","placed")}})
                previous = len(rows)
            if (folder/"verified_summary.json").exists():
                assert [r["seed"] for r in rows] == list(range(50))
                table = wandb.Table(columns=["seed","steps","grasped","lifted","placed","video"])
                for r in rows:
                    table.add_data(*(r[k] for k in ("seed","steps","grasped","lifted","placed")),
                                   wandb.Video(str(folder/r["video"]),format="mp4"))
                run.log({"eval/episodes":table,"eval/place_pct":2*sum(r["placed"] for r in rows)})
                return
            time.sleep(25)


if __name__ == "__main__":
    if sys.argv[1:] == ["early-200-r32"]:
        policy(200, 32, training_only=True)
    elif sys.argv[1:] == ["policies"]:
        for n in (200,500,700,1000):
            for rank in (32,64):
                marker = root/f".uploaded-aug{n}-r{rank}"
                if marker.exists():
                    continue
                policy(n,rank)
                marker.touch()
    elif sys.argv[1:] in ([], ["generation"]):
        generation()
    else:
        raise SystemExit("Expected generation, policies, or early-200-r32")
