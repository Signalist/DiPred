#!/usr/bin/env bash
# Scoring the registered panel uses the exact published checkpoints and their original hashes.
set -euo pipefail
cd "$(dirname "$0")"
source ref_env.sh
python ref_external.py foil
python ref_external.py legacy
python ref_context.py
python ref_summary.py
