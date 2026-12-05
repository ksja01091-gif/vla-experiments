#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
project=$(dirname "$PWD")
old="$project/holder_pi05_10demo"
source_data="$project/panda_holder_wide10_20261205_v1/dataset"
python="$project/source/.venv/bin/python"
exec 7>>setup.lock
flock -n 7 || exit 0
for file in pi05_10_policy.py pi05_10_eval.py pi05_10_prepare.py pi05_10_run.sh; do
    cp "$old/$file" .
    cmp "$old/$file" "$file"
done
if [[ ! -e base ]]; then ln -s "$old/base" base; fi
"$python" - "$old" "$source_data" <<'PY'
import json, sys
from pathlib import Path
old, source = map(Path, sys.argv[1:])
manifest = json.loads((source / 'manifest.json').read_text())
assert len(manifest['episodes']) == 10 and manifest['total_steps'] == 6049
assert all(r['replay_lift'] and r['replay_place'] for r in manifest['episodes'])
wheel = json.loads((old / 'sp-wheel.json').read_text())
for w in wheel['urls']:
    local = old / w['filename']
    if local.is_file():
        w['url'] = local.as_uri()
Path('sp-wheel.json').write_text(json.dumps(wheel))
PY
if [[ ! -f deps/sentencepiece/__init__.py || ! -f train_stats.json ]]; then
    "$python" pi05_10_prepare.py "$source_data" "$PWD"
fi
sha256sum pi05_10_policy.py pi05_10_eval.py pi05_10_prepare.py pi05_10_run.sh > protocol.sha256
exec bash pi05_10_run.sh
