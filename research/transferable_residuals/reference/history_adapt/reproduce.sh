#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
run=$(mktemp -d "$here/../history-adapt-retrain.XXXXXX")
cp "$here"/*.py "$here"/PROTOCOL.md "$here"/PARTS_PROTOCOL.md "$run"
cd "$run"
source ../ref_env.sh
python train.py --micro
python train_modal.py
python train_kernel.py
python train.py --arms backtest no_backtest direct --seeds 7 109
python train.py --arms backtest no_backtest direct --steps 3000 --tag _long
python train_kernel.py --arms calibrated ignore_backtest --seeds 7 109
python verify.py
python cost.py
python score.py freeze
python score.py source
python score.py used
python readout_parts.py
python score_parts.py
python summarize.py
echo "Research outputs: $run"
