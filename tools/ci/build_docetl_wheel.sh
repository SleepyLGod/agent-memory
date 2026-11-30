#!/usr/bin/env bash
# Build the locked DocETL extension; optionally use a local upstream Git checkout.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
if (( $# > 1 )); then
    echo "Usage: bash tools/ci/build_docetl_wheel.sh [UPSTREAM_CHECKOUT]" >&2
    exit 2
fi
base=953d0b3fe89794a7c745556480490ddb52435b65
work=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/docetl-build.XXXXXXXX")
echo "DocETL build: $work"
if (( $# == 1 )); then
    upstream=$1
else
    upstream="$work/upstream"
    git init --quiet "$upstream"
    git -C "$upstream" fetch --quiet --depth=1 https://github.com/ucbepic/docetl.git "$base"
fi
mkdir -p "$work/source"
git -C "$upstream" archive "$base" | tar -x -C "$work/source"
git -C "$work/source" apply "$root/packages/docetl-extension/docetl-0.3.0-am.2.patch"
uv venv --no-project --python 3.12 "$work/build-env"
py="$work/build-env/bin/python"
uv pip install --python "$py" hatchling==1.27.0 packaging==26.2 pathspec==1.1.1 \
    pluggy==1.6.0 trove-classifiers==2026.9.21.13
(cd "$work/source" && SOURCE_DATE_EPOCH=1700000000 "$py" -m hatchling build -t wheel -d "$work/dist")
"$py" - "$root" "$work/dist" <<'PY'
import hashlib
from pathlib import Path
import shutil
import sys
import tomllib

root, dist = map(Path, sys.argv[1:])
project = tomllib.loads((root / "pyproject.toml").read_text())
target = root / project["tool"]["uv"]["sources"]["docetl"]["path"]
lock = tomllib.loads((root / "uv.lock").read_text())
package, = (p for p in lock["package"] if p["name"] == "docetl")
wheel, = package["wheels"]
built = dist / target.name
actual = "sha256:" + hashlib.sha256(built.read_bytes()).hexdigest()
if actual != wheel["hash"]:
    raise SystemExit(f"DocETL wheel differs from uv.lock: {actual}")
if target.exists():
    if hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(built.read_bytes()).digest():
        raise SystemExit(f"Refusing to replace a different existing wheel: {target}")
else:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(built, target)
print(f"Verified {target.name}: {actual}")
PY
