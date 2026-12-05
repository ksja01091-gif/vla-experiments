"""Verify remaining independent episodes in parallel and publish finished files."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import run_wide10 as collector

ROOT = Path(__file__).resolve().parent


def check(seed):
    record = json.loads((ROOT / 'checks' / f'collect-{seed}.json').read_text())
    target = ROOT / 'dataset' / 'rgb' / f'seed-{seed}.h5'
    if target.exists():
        return
    scratch = ROOT / 'replay_workers' / str(seed)
    for folder in ('dataset/rgb', 'dataset/sources', 'checks'):
        (scratch / folder).mkdir(parents=True, exist_ok=True)
    if not (scratch / 'candidates').exists():
        (scratch / 'candidates').symlink_to(ROOT / 'candidates', target_is_directory=True)
    collector.ROOT = scratch
    collector.replay(record)
    try:
        os.link(scratch / 'dataset' / 'rgb' / target.name, target)
    except FileExistsError:
        return
    for name in (f'dataset/sources/seed-{seed}.npz', f'checks/replay-{seed}.json'):
        os.link(scratch / name, ROOT / name)


if __name__ == '__main__':
    with ProcessPoolExecutor(5) as workers:
        list(workers.map(check, range(862505, 862510)))
