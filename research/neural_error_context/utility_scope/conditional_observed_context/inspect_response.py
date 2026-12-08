"""Separate held alignment and action energy in the fitted odd increment."""

from context_data import CASE, ROOT, SEEDS, load_groups, score_components

import numpy as np
import pandas as pd
import torch

from fit_parity import parity_pack, replay_model
from fit_phase import GZIP, save
from history_basis import native_defaults
from kinematics_data import device, digest

OUT = ROOT/"response_audit"


@torch.inference_mode()
def run():
    _,groups,fixed,identity = load_groups(with_shear=True)
    anchor = fixed["anchor"]
    rows = []
    for meta,fields in groups:
        pack = parity_pack(meta,{k:v for k,v in fields.items() if k!="y"},anchor)
        for seed in SEEDS:
            directory = ROOT/("parity" if seed==42 else f"parity_{seed}")
            p,b = replay_model(directory/"odd_aligned",pack,"odd_aligned",480)
            v = {k:x.numpy() for k,x in score_components(fields["y"],fields[anchor],p,b).items()}
            v["risk_sign_reversed"] = v["risk_motion"]+v["align"]+v["power"]
            actual_reverse = (fields["y"]-(b-(p-b))).square().mean((1,2,3,4)).numpy()
            np.testing.assert_allclose(v["risk_sign_reversed"],actual_reverse,atol=2e-7,rtol=1e-4)
            rows.append(meta[CASE].assign(seed=seed,**v))
    OUT.mkdir(exist_ok=True)
    pd.concat(rows,ignore_index=True).to_csv(OUT/"by_window.csv.gz",index=False,compression=GZIP)
    save(OUT,code=digest(ROOT/"inspect_response.py"),data=identity,new_native_denoises=0,
         new_confirmation_opened=0,flip_is_same_weight_diagnostic=True)


if __name__=="__main__":
    device()
    native_defaults()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
