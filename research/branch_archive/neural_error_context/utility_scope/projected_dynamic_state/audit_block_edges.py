"""Measure actual lag-one risk on within-block and crossing transitions."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from block_data import HERE, assemble
from fit_block_state import SEEDS
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from fit_slow_state import OUT as FIT, eval_arm
from kinematics_data import digest
from slow_state import SlowHead, slow_pack

OUT = HERE/"block_edges"
ARM = "slow_signed_parallel"
EDGES = (6,11,16)


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    _,held,alpha,_,identity = assemble()
    prep = [(r,b,slow_pack(r,b,pts,alpha)) for r,b,pts in held]
    raw,ids = [],{}
    for seed in SEEDS:
        private = FIT/str(seed)/ARM
        trusted(private,"step480.pt")
        ids[seed] = digest(private/"receipt.json")
        for r,b,features in prep:
            net = SlowHead(features.high.phase.shared.shape[1]).cuda().eval()
            net.load_state_dict(torch.load(private/"step480.pt",map_location="cpu",weights_only=True))
            result,delta,slow = eval_arm(net,features,ARM)
            anchor = features.anchor.cpu()
            e = b["y"]-anchor
            base = e.diff(dim=2).square().mean((1,3,4)).numpy()
            full = (b["y"]-result).diff(dim=2).square().mean((1,3,4)).numpy()
            fast = (e-delta+slow).diff(dim=2).square().mean((1,3,4)).numpy()
            cols = ["domain","panel","file","member","origin","input_sha256"]
            for lead in range(2,21):
                j = lead-2
                if lead not in EDGES:
                    np.testing.assert_allclose(full[:,j],fast[:,j],rtol=3e-6,atol=2e-9)
                raw.append(r[cols].assign(seed=seed,lead=lead,crosses=lead in EDGES,base=base[:,j],
                                          full=full[:,j],without_slow=fast[:,j]))
    table = pd.concat(raw,ignore_index=True)
    table.to_csv(OUT/"physical_transitions.csv.gz",index=False,compression=GZIP)
    dims = ["domain","panel"]
    quantities = ["base","full","without_slow"]
    f = table.groupby([*dims,"file","lead","crosses"])[quantities].mean()
    mode = f.groupby(level=[*dims,"crosses"]).mean()
    rel = mode.assign(full_gain_pct=100*(1-mode.full/mode.base),fast_gain_pct=100*(1-mode.without_slow/mode.base))
    rel.reset_index().to_csv(OUT/"inside_and_crossing.csv",index=False)
    pooled = f.assign(slow_cost=f.full-f.without_slow).groupby([*dims,"file"])[["base","slow_cost"]].mean().groupby(level=dims).mean()
    pooled = pooled.assign(slow_cost_relative_full_lag1_pct=100*pooled.slow_cost/pooled.base)
    pooled.reset_index().to_csv(OUT/"slow_cost.csv",index=False)
    save(OUT,code=digest(Path(__file__)),data=identity,fits=ids,boundary_leads=EDGES,
         new_native_denoises=0,new_confirmation_opened=0)
    print(rel.reset_index().query('domain!="source"')[
        ["domain","panel","crosses","full_gain_pct","fast_gain_pct"]].round(4).to_string(index=False))


if __name__=="__main__":
    setup()
    run()
