#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
root=$PWD
source ../holder_pi05_mimicgen_paired1000_20261203/env.sh
exec 7>>run.lock
targets=(8000 16000)
if [[ ${1:-} == "direct50k" ]]; then
    flock 7
    test -s step8000/verified_summary.json || { echo "8k evaluation is required"; exit 1; }
    targets=(16000 50000)
elif [[ ${1:-} == "32000" ]]; then
    flock 7
    test -s step16000/verified_summary.json || { echo "16k evaluation must finish before 32k"; exit 1; }
    targets=(32000)
else
    flock -n 7 || exit 0
fi
trap 'echo "ERROR line=$LINENO status=$? $(date -Is)"' ERR
if [[ ! -f prepared.json ]]; then "$sim" -u ladder.py cache; fi
exec 9>>"$project/panda_can_scripted_molmoact2_20261126/run-gpu.lock"
flock 9
for target in "${targets[@]}"; do
    cd "$root"
    "$sim" ladder.py setup "$target"
    cd "step$target"
    if [[ ! -e training.json ]]; then
        PYTHONPATH="$PWD/deps" "$trainer" - <<'PY'
import json
import numpy as np
import torch
from pathlib import Path
p = json.loads(Path("continuation.json").read_text())
c = torch.load("train-resume.pt",map_location="cpu",weights_only=False)
s = c["step"]
assert p["previous_step"] <= s <= p["target"] and c["optimizer"]["state"]
r = np.random.default_rng(777)
r.integers(len(np.load("end.npy", mmap_mode="r")), size=(s,8))
assert r.bit_generator.state == c["rng"]
print(f"Continuing original adapter, optimizer and RNG from step {s}", flush=True)
PY
        PYTHONPATH="$PWD/deps" "$trainer" -u pi05_10_policy.py train
    fi
    if [[ ${1:-} == "direct50k" && $target == 16000 ]]; then
        echo "16k checkpoint retained; proceeding directly to 50k without an intermediate evaluation"
        continue
    fi
    if [[ ! -e results.json ]]; then
        if [[ -e socket.txt ]]; then mv socket.txt "socket.old.$(date +%s)"; fi
        PYTHONPATH="$PWD/deps" "$trainer" -u pi05_10_policy.py serve >server.log 2>&1 &
        server=$!
        trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
        for ((i=0; i<300; i++)); do
            [[ -s socket.txt ]] && break
            kill -0 "$server"
            sleep 2
        done
        [[ -S $(cat socket.txt) ]]
        PYTHONPATH="$holder/overlay" "$sim" -u pi05_10_eval.py
        kill "$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
        trap - EXIT
    fi
    "$sim" "$root/ladder.py" verify "$target"
done
echo "DONE $(date -Is)"
