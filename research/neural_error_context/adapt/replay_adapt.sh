#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here"
source setup.sh
python adapt_score.py --tags '' _biv _biv_long _biv_hide _biv_natural --tag _final
python condition_probe.py
python audit_solver.py
python check_cost.py
python adapt_tables.py
