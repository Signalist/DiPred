#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
python e0.py
python build.py
python fit.py
python sensitivity_summary.py
python tangent.py
python fit_tangent.py
python audit_issue.py
python profile_native.py
python curves.py
