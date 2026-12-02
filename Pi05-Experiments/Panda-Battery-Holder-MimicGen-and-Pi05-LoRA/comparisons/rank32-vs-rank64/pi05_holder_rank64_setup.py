"""Prepare an isolated rank-64 repeat from a completed rank-32 holder experiment."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def prepare(baseline, out):
    baseline = baseline.resolve(strict=True)
    out = out.resolve()
    if out == baseline or out.parent != baseline.parent:
        raise ValueError("Give the new run its own directory next to the rank-32 run")
    training = json.loads((baseline / "training.json").read_text())
    expected = {"rank": 32, "seed": 777, "step": 2000, "batch_size": 8, "trainable_parameters": 2705408}
    if any(training[k] != value for k, value in expected.items()):
        raise ValueError("Unexpected baseline training settings")
    if json.loads((baseline / "results.json").read_text())["eval_seeds"] != list(range(50)):
        raise ValueError("Incomplete rank-32 baseline")
    out.mkdir(exist_ok=False)
    for name in ("base", "deps", "external.npy", "wrist.npy", "state.npy", "action.npy", "end.npy", "train_stats.json"):
        target = (baseline / name).resolve(strict=True)
        (out / name).symlink_to(target, target_is_directory=target.is_dir())
    for name in ("pi05_10_run.sh", "pi05_10_eval.py", "pi05_10_verify.py"):
        shutil.copy2(baseline / name, out / name)
    source = (baseline / "pi05_10_policy.py").read_text()
    edits = {
        "LoraConfig(r=32, lora_alpha=32,": "LoraConfig(r=64, lora_alpha=64,",
        "batch_size=BATCH, rank=32,": "batch_size=BATCH, rank=64, lora_alpha=64,",
    }
    for old, new in edits.items():
        if source.count(old) != 1:
            raise ValueError("Unexpected trainer source; check the rank settings before running")
        source = source.replace(old, new)
    (out / "pi05_10_policy.py").write_text(source)
    inputs = {}
    for name in ("external.npy", "wrist.npy", "state.npy", "action.npy", "end.npy", "train_stats.json"):
        with (out / name).open("rb") as stream:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                checksum.update(chunk)
        inputs[name] = checksum.hexdigest()
    (out / "comparison_config.json").write_text(json.dumps({
        "base": training["pretrained"], "baseline_rank": 32, "rank": 64, "alpha": 64,
        "alpha_over_rank": 1, "seed": 777, "updates": 2000, "batch_size": 8,
        "starting_adapter": "fresh", "demos": 10, "augmented_demos": 0,
        "eval_seeds": list(range(50)), "shared_input_sha256": inputs,
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.baseline, args.out)
