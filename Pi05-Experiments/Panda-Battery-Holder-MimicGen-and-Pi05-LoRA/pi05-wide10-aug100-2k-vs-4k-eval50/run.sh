#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
root=$PWD
source ../holder_pi05_mimicgen_paired1000_20261203/env.sh
exec 7>>run.lock
flock -n 7 || exit 0
trap 'echo "ERROR line=$LINENO status=$? $(date -Is)"' ERR
if [[ ! -f prepared.json ]]; then "$sim" prepare_resume.py; fi
exec 9>>"$project/panda_can_scripted_molmoact2_20261126/run-gpu.lock"
echo "Waiting for A100 $(date -Is)"
flock 9
if [[ ! -f training.json ]]; then
    PYTHONPATH="$root/deps" "$trainer" - <<'PY'
from pathlib import Path
import json, hashlib, numpy as np, torch
p = Path("train-resume.pt")
c = torch.load(p, map_location="cpu", weights_only=False)
s = c["step"]
assert 2000 <= s <= 4000 and c["optimizer"]["state"]
if s == 2000:
    assert hashlib.sha256(p.read_bytes()).hexdigest() == json.loads(Path("prepared.json").read_text())["initial_checkpoint_sha256"]
g = np.random.default_rng(777)
g.integers(len(np.load("end.npy", mmap_mode="r")), size=(s,8))
assert c["rng"] == g.bit_generator.state
print(f"Continuing original LoRA and optimizer from update {s}", flush=True)
PY
    echo "TRAIN $(date -Is)"
    PYTHONPATH="$root/deps" "$trainer" pi05_10_policy.py train
fi
if [[ ! -f results.json ]]; then
    echo "EVAL 50 holds, seeds 0..49 $(date -Is)"
    if [[ -e socket.txt ]]; then mv socket.txt "socket.previous.$(date +%s)"; fi
    PYTHONPATH="$root/deps" "$trainer" pi05_10_policy.py serve >server.log 2>&1 &
    server=$!
    trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
    for ((i=0; i<300; i++)); do
        [[ -s socket.txt ]] && break
        kill -0 "$server"
        sleep 2
    done
    [[ -S $(cat socket.txt) ]]
    PYTHONPATH="$holder/overlay" "$sim" pi05_10_eval.py
fi
"$sim" compare_steps.py
echo "DONE $(date -Is)"
