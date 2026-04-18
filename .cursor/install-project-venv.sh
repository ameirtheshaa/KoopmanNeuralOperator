#!/usr/bin/env bash
# Idempotent Cloud Agent update: ensure Python 3.12 venv at /workspace/.venv and sync deps.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON_BIN:-python3.12}"

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "error: $PY not found (image should include python3.12)" >&2
  exit 1
fi

if [[ ! -d .venv ]]; then
  "$PY" -m venv .venv
elif ! .venv/bin/python -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)' 2>/dev/null; then
  rm -rf .venv
  "$PY" -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
