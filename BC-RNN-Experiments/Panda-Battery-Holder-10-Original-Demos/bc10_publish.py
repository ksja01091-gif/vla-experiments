"""Record the 10-source training curve and the verified held-out evaluation."""
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import wandb


def main(root):
    cfg = json.loads((root / "training.json").read_text())
    keys = ("grasped", "lifted", "placed")
    run_id = "panda-holder-bcrnn-original10-s777-2k-20261202"
    metrics = {"train/wall_seconds": cfg["train_seconds"]}
    cfg.update(demos=10, source="scripted", mimicgen_generated_demos=0,
               pretrained=False, lora=False, eval_seeds="0-49")
    with wandb.init(entity="gist-infonet", project="xenoarm-proposal", id=run_id, resume="allow",
                    name="Panda | Battery holder | BC-RNN from scratch | 10 scripted demos | 50 trials",
                    config=cfg, job_type="evaluation") as run:
        if not run.resumed:
            for line in (root / "training_curve.log").read_text().splitlines():
                match = re.fullmatch(r"train (\d+)/2000 nll=([-\d.]+) elapsed=([\d.]+)s", line)
                if match:
                    step, loss, elapsed = match.groups()
                    run.log({"train/nll": float(loss), "train/elapsed_seconds": float(elapsed)},
                            step=int(step))
        if not (root / "results.json").exists():
            run.summary.update(metrics)
            print(run.url)
            return
        result = json.loads((root / "results.json").read_text())
        rows = [json.loads((root / "episodes" / f"{i}.json").read_text()) for i in range(50)]
        assert [row["seed"] for row in rows] == result["eval_seeds"] == list(range(50))
        assert all(sum(row[k] for row in rows) == result[k] for k in keys)
        assert all(row["success"] == row["placed"] for row in rows)
        metrics.update({"eval/trials": len(rows), "eval/success_pct": result["success_pct"]})
        metrics.update({f"eval/{k}": result[k] for k in keys})
        columns = ["seed", "steps", *keys]
        episodes = wandb.Table(columns=[*columns, "external_and_wrist_video"])
        for row in rows:
            video = wandb.Video(str(root / row["video"]), format="mp4")
            episodes.add_data(*(row[k] for k in columns), video)
        run.log({"eval/episodes": episodes, **metrics})
        run.summary.update(metrics)
    verified = wandb.Api(timeout=30).run(f"gist-infonet/xenoarm-proposal/{run_id}")
    with TemporaryDirectory() as tmp:
        with verified.file("wandb-summary.json").download(root=tmp) as stream:
            saved = json.load(stream)
    assert saved["eval/trials"] == 50 and saved["eval/placed"] == result["placed"]
    entries = [item.manifest.entries for item in verified.logged_artifacts()
               if "eval/episodes.table.json" in item.manifest.entries]
    assert any(sum(name.endswith(".mp4") for name in entry) == 50 for entry in entries)
    print(verified.url)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
