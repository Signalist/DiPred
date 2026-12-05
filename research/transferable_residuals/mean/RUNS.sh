#!/usr/bin/env bash
# Replay from this directory, assuming the identified frozen weights/data caches are available.
set -euo pipefail
cd "$(dirname "$0")"
source ../../residual_campaign/setup.sh
python train.py --arms physical standard joint --seeds 42
python train.py --arms sout_std endpoint_fm_std endpoint_std sout --seeds 42
python train.py --arms standard physical --seeds 43 44
python train.py --arms weight_window weight_site weight_sitewindow
python train.py --arms standard_noscale weight_shuffled --steps 2250
python train.py --fit-holdout --arms standard standard_noscale weight_shuffled weight_site weight_window weight_sitewindow physical --steps 2250
python train.py --arms biv weight_condition weight_file --steps 2250
python train.py --fit-holdout --arms biv weight_condition weight_file --steps 2250
python train.py --arms standard_noscale biv --seeds 43 44 --steps 2250
python train.py --arms joint_std
python cross_moments.py
python cross_moments.py --fit-holdout
python cross_moments.py --arms cf_var cf_var_pool
python cross_moments.py --fit-holdout --arms cf_var cf_var_pool
python cross_moments.py --arms cf_var --seeds 43 44
python train.py --arms biv_noscale --steps 2250
python time_weights.py
python check_issue.py
python verify_cli.py
python verify_support.py
python evaluate_mean.py --flow --out base
python evaluate_mean.py --arms physical standard joint joint_std standard_noscale weight_file weight_condition weight_window weight_site weight_sitewindow weight_shuffled biv biv_noscale cf_file cf_var cf_var_pool cf_condition cf_global sout_std sout endpoint_fm_std endpoint_std --out mean
python evaluate_holdouts.py
python distribution.py
python risk_bands.py
python summary.py
python plot_mean.py
python verify.py
python make_report.py
python ledger.py
