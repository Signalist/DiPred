"""Score composition with the frozen legal selector in physical units."""

from pathlib import Path

import numpy as np
import pandas as pd

from block_data import HERE
from fit_block_state import OUT as HIGH, SEEDS
from fit_phase import save, trusted
from kinematics_data import digest
from replay_slow_anchor import OUT as REPLAY
from score_block_state import DISPLAY, figures, stats
from score_slow_state import DISPLAY as SLOW_LABELS

OUT = HERE/"anchor_score"


def run():
    OUT.mkdir(exist_ok=True)
    for name in ("physical_leads.csv.gz","selector_physical_leads.csv.gz","risk_identity.csv.gz"):
        trusted(REPLAY,name)
    raw = pd.read_csv(REPLAY/"physical_leads.csv.gz",low_memory=False)
    selector = pd.read_csv(REPLAY/"selector_physical_leads.csv.gz",low_memory=False)
    original = HIGH/"42"
    trusted(original,"references.csv.gz")
    old = pd.read_csv(original/"references.csv.gz",low_memory=False)
    baseline = pd.concat((old,selector),ignore_index=True)
    refs = pd.concat([baseline.assign(seed=seed) for seed in SEEDS],ignore_index=True)
    ds = stats(raw,refs,OUT,tuple(raw.arm.unique()))
    figures(raw,refs,OUT,{**DISPLAY,**SLOW_LABELS})
    check = pd.read_csv(REPLAY/"risk_identity.csv.gz")
    delta = (check.gain_fixed-check.gain_adaptive).abs()
    save(OUT,code=digest(Path(__file__)),score_code=digest(HERE/"score_block_state.py"),
         replay=digest(REPLAY/"receipt.json"),references=digest(original/"receipt.json"),
         mean_identity_error=float(delta.mean()),max_identity_error=float(delta.max()),
         new_native_denoises=0,new_confirmation_opened=0)
    v = ds.query('seed=="mean_seed" and domain!="source" and checkpoint==480 and metric=="mse"')
    v = v[v.reference.isin(("strict_history","signed_selector","prior_odd","slow_motion_recurrent"))]
    print(v[["domain","panel","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
