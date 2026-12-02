"""Pair the two holder evaluations by scene and summarize the observed rank differences."""
import argparse
import csv
import json
from pathlib import Path


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_run(root, rank):
    training = load_json(root / "training.json")
    result = load_json(root / "results.json")
    assert (training["rank"], training["seed"], training["step"], training["batch_size"]) == (rank, 777, 2000, 8)
    assert result["eval_seeds"] == list(range(50))
    rows = [load_json(root / "episodes" / f"{seed}.json") for seed in range(50)]
    for seed, row in enumerate(rows):
        assert row["seed"] == seed and row["placed"] <= row["lifted"] <= row["grasped"]
        assert (root / row["video"]).stat().st_size > 0
    for key in ("grasped", "lifted", "placed"):
        assert sum(r[key] for r in rows) == result[key]
    return training, rows


def compare(rank32_dir, rank64_dir, output):
    runs = [read_run(rank32_dir, 32), read_run(rank64_dir, 64)]
    assert load_json(rank32_dir / "train_stats.json") == load_json(rank64_dir / "train_stats.json")
    train32, train64 = [run[0] for run in runs]
    for key in ("pretrained", "batch_size", "seed", "step", "chunk_size", "replan", "lora_modules"):
        assert train32[key] == train64[key], key
    assert train64["trainable_parameters"] == 2 * train32["trainable_parameters"]
    pairs = []
    for a, b in zip(runs[0][1], runs[1][1]):
        assert len(a["start_xyz"]) == len(b["start_xyz"]) == 3
        assert all(abs(x - y) <= 1e-7 for x, y in zip(a["start_xyz"], b["start_xyz"]))
        row = dict(seed=a["seed"], **dict(zip(("start_x_m", "start_y_m", "start_z_m"), a["start_xyz"])))
        for rank, episode in ((32, a), (64, b)):
            for key in ("grasped", "lifted", "placed", "steps"):
                row[f"r{rank}_{key}"] = episode[key]
        pairs.append(row)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "paired-eval50.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    summary = {}
    for key in ("grasped", "lifted", "placed"):
        a = {r["seed"] for r in pairs if r[f"r32_{key}"]}
        b = {r["seed"] for r in pairs if r[f"r64_{key}"]}
        summary[key] = dict(rank32=len(a), rank64=len(b), both=len(a & b),
                            rank32_only=sorted(a - b), rank64_only=sorted(b - a),
                            difference_percentage_points=(len(b) - len(a)) * 2)
    (output / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rank32_dir", "rank64_dir", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.rank32_dir, args.rank64_dir, args.output), indent=2))
