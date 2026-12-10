#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../../setup.sh
python train_history.py
python evidence.py
python fit_fields.py
python fit_fields.py --steps 1800 --arms signed no_backtest
python probes.py
python tabulate.py
python detail.py
python audit.py
