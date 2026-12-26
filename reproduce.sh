#!/usr/bin/env bash
# One command per paper: datasets, training, evaluation, figures and tables.
#   ./reproduce.sh vp  [options]     Variant Parallelism, IEEE Internet of Things Journal 2024
#   ./reproduce.sh vip [options]     VIP, Globecom 2025
# Uses the active virtual environment, or creates .venv. `./reproduce.sh --help` lists the options.
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${VIRTUAL_ENV:-}" ] && ! python3 -c "import variant_parallelism, tensorflow" 2> /dev/null; then
  if [ ! -f .venv/ready ]; then
    python=
    for p in python3.12 python3; do
      if "$p" -c "import sys, ensurepip; sys.exit(sys.version_info[:2] != (3, 12))" 2> /dev/null; then
        python=$p
        break
      fi
    done
    if [ -z "$python" ]; then
      echo "The pinned packages need Python 3.12 with the venv module, which was not found." >&2
      echo "Install it, for example with 'uv python install 3.12' or conda, or use the container" >&2
      echo "(docs/docker.md)." >&2
      exit 1
    fi
    rm -rf .venv
    "$python" -m venv .venv
    .venv/bin/pip install -r requirements-lock.txt
    .venv/bin/pip install --no-deps -e .
    touch .venv/ready
  fi
  . .venv/bin/activate
fi
exec python3 scripts/reproduce.py "${@:---help}"
