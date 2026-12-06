"""Track one continued training curve, and log videos and paired outcomes for each checkpoint."""
import json
from pathlib import Path
import subprocess
import sys
import time

import wandb


def sync_training(run, stage_path, last_step):
    query = f"test ! -f {stage_path}/history.jsonl || cat {stage_path}/history.jsonl"
    proc = subprocess.run(["/mnt/c/Windows/System32/OpenSSH/ssh.exe","-q","-T","-o","BatchMode=yes",
        "-o","ConnectTimeout=10",host,query],capture_output=True,text=True,timeout=45)
    if proc.returncode:
        return last_step
    for line in proc.stdout.splitlines():
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if data["step"] > last_step:
            last_step = data["step"]
            run.log({"train/updates":last_step,"train/loss":data["loss"],
                "train/total_seconds":data["training_seconds"],"train/peak_gpu_gib":data["peak_allocated_gib"]})
    return last_step


output, host, remote = sys.argv[1:4]
extend = sys.argv[4:] == ["32000"]
direct = sys.argv[4:] == ["direct50k"]
output = Path(output).resolve()
output.mkdir(parents=True,exist_ok=True)
if extend:
    while not (output/"wandb_finished.txt").exists():
        time.sleep(45)
run = wandb.init(entity="gist-infonet",project="xenoarm-proposal",
    id="holder-wide10-aug100-r32-8k16k-20261206",resume="allow",dir=str(output),
    name="Panda holder | 10 + 100 demos | Pi0.5 LoRA r32 | "+("4k to 32k" if extend else "4k to 8k to 16k"),
    group="panda-holder-wide10-mimicgen-pi05-20261205",config=dict(original=10,augmented=100,
        seed=777,batch_size=8,rank=32,resumed_at=4000,eval_seeds=list(range(50))))
run.config.update({"checkpoints": ([8000,50000] if direct else [8000,16000,32000] if extend else [8000,16000])}, allow_val_change=True)
if direct:
    run.name = "Panda holder | 10 + 100 demos | Pi0.5 LoRA r32 | 4k to 50k"
if extend:
    run.name = "Panda holder | 10 + 100 demos | Pi0.5 LoRA r32 | 4k to 32k"
(output/"wandb_url.txt").write_text(run.url)
run.define_metric("train/*",step_metric="train/updates")
run.define_metric("eval/*",step_metric="eval/checkpoint")
last_step = int(run.summary.get("train/updates",4000))
last_eval = int(run.summary.get("eval/checkpoint",0))
baseline = output.parent/"pi05-wide10-aug100-r32-steps4000-eval50-20261206"/"verified_summary.json"
old = json.loads(baseline.read_text())["metrics"]
for s in (2000,4000):
    if s > last_eval:
        run.log({"eval/checkpoint":s,"eval/episodes":50,
            **{f"eval/{m}_pct":v[f"step{s}"]*2 for m,v in old.items()}})
stages = (8000,16000,50000) if direct else (32000,) if extend else (8000,16000)
for s in stages:
    local = output/f"step{s}"
    while True:
        try:
            last_step = sync_training(run, f"{remote}/step{s}", last_step)
        except subprocess.TimeoutExpired:
            pass
        if direct and s == 16000 and last_step >= 16000:
            break
        if (local/"download_verified").exists():
            break
        time.sleep(45)
    if s <= last_eval or (direct and s == 16000):
        continue
    metrics = json.loads((local/"verified_summary.json").read_text())["metrics"][str(s)]
    table = wandb.Table(columns=["seed","grasp","lift","place","stage","external and wrist cameras"])
    for seed in range(50):
        row = json.loads((local/"episodes"/f"{seed}.json").read_text())
        table.add_data(seed,row["grasped"],row["lifted"],row["placed"],row["diagnosis"]["stage"],
            wandb.Video(str(local/row["video"]),format="mp4"))
    run.log({"eval/checkpoint":s,"eval/episodes":50,f"videos/step{s}":table,
        **{f"eval/{m}_pct":metrics[m]*2 for m in ("grasped","lifted","placed")}})
run.finish()
(output/("wandb_finished_50k.txt" if direct else "wandb_finished_32k.txt" if extend else "wandb_finished.txt")).write_text("Uploaded verified evaluations.")
