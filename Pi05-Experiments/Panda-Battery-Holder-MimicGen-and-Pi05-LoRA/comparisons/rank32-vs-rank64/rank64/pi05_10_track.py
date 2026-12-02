"""Mirror actual recorded progress, per-layout results and videos to the team W&B."""
import argparse
import json
import time
from pathlib import Path

import wandb


def main(root, rank):
    run_id = "panda-holder-pi05-original10-s777-2k-v1"
    if rank == 64:
        run_id = "panda-holder-pi05-original10-r64-s777-2k-v1"
    with wandb.init(entity="gist-infonet", project="xenoarm-proposal",
                    id=run_id, resume="allow",
                    name=f"Panda | Battery holder | Pi0.5 LoRA rank {rank} | 10 original demos | 50 trials",
                    config=dict(model="lerobot/pi05_base", demos=10, augmented=0, seed=777, batch=8,
                                training_updates=2000, rank=rank, lora_alpha=rank, eval_seeds="0-49", max_episode_steps=800,
                                replanning_interval=10)) as run:
        print(run.url, flush=True)
        last = int(run.summary.get("train/updates", 0))
        n = -1
        run.define_metric("train/*", step_metric="train/updates")
        while True:
            if (root / "history.jsonl").exists():
                for line in (root / "history.jsonl").read_text().splitlines():
                    row = json.loads(line)
                    if row["step"] > last:
                        last = row["step"]
                        run.log({"train/updates": last, "train/loss": row["loss"],
                                 "train/seconds": row["training_seconds"], "train/peak_gib": row["peak_allocated_gib"]})
            rows = [json.loads(p.read_text()) for p in (root / "episodes").glob("*.json")]
            if rows and len(rows) != n:
                n = len(rows)
                run.log({"eval/completed": n, **{f"eval/{k}": sum(r[k] for r in rows) for k in ("grasped","lifted","placed")}})
            if (root / "results.json").exists():
                results = json.loads((root / "results.json").read_text())
                rows.sort(key=lambda r:r["seed"])
                assert [r["seed"] for r in rows] == list(range(50)) and all(sum(r[k] for r in rows)==results[k] for k in ("grasped","lifted","placed"))
                table = wandb.Table(columns=["seed","steps","grasped","lifted","placed","external_and_wrist_video"])
                for r in rows:
                    table.add_data(*(r[k] for k in ("seed","steps","grasped","lifted","placed")),
                                   wandb.Video(str(root / r["video"]),format="mp4"))
                run.log({"eval/episodes":table,"eval/success_pct":results["success_pct"]})
                return
            time.sleep(20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--rank", type=int, choices=(32, 64), default=32)
    args = parser.parse_args()
    main(args.root.resolve(), args.rank)
