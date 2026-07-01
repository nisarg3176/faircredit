#!/usr/bin/env bash
# End-to-end reproduction wrapper. Equivalent to: python run_all.py
# Run from anywhere; it resolves paths relative to this script.
set -euo pipefail
cd "$(dirname "$0")"
python3 run_all.py "$@"
