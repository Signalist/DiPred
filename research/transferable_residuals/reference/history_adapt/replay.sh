#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here"
source ../ref_env.sh
python score.py source
python score.py used
python score_parts.py
python summarize.py
