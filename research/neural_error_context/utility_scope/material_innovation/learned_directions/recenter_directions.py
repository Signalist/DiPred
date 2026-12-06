"""Repeat the matched learned-basis trial with a frozen strong direct center."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_material import REFERENCES, banks, fixed_scales, schedule, set_device
from frozen_inputs import dependencies
from kinematics_data import digest
from learned_basis import ANCHOR, ARMS, HERE, inputs
from physical_metrics import rows
from state_data import CHECKPOINT
from train_directions import diagnostic, output, report, restore, train

STRONG = "prior_final"
OUT = HERE/"strong"


@torch.inference_mode()
def recheck(root,pools,indexes,fit,steps):
    raw, diag = [], []
    for step in steps:
        models = {k:restore(root,k,step,a["weights"][str(step)]) for k,a in fit.items()}
        for bank,index in zip(pools,indexes):
            results = []
            for start in range(0,len(index),12):
                ids = np.arange(start,min(len(index),start+12))
                meta = index.iloc[ids].to_dict("records")
                truth, center = bank["y"][ids],bank[STRONG][ids]
                for k in REFERENCES:
                    results.extend(rows(meta,k,bank[k][ids],truth,center))
                fitted = {arm:output(model,inputs(bank,ids,arm),arm) for arm,model in models.items()}
                for arm, result in fitted.items():
                    results.extend(rows(meta,arm,center+result[0],truth,center))
                diag.append(diagnostic(meta,step,fitted,truth-center))
            raw.append(pd.DataFrame(results).assign(checkpoint=step))
            print(index.panel.iloc[0],step,"strong-centered physical leads",len(results),flush=True)
    return pd.concat(raw,ignore_index=True),pd.concat(diag,ignore_index=True)


def main(args):
    set_device()
    root = OUT/str(args.seed)
    root.mkdir(parents=True,exist_ok=True)
    p,index,source = banks()
    norms = fixed_scales(p[0],index[0])
    divisors = [torch.tensor([norms[k] for k in frame.domain],device="cuda",dtype=torch.float32) for frame in index[:2]]
    pristine = [{"original":b[ANCHOR],**b,ANCHOR:b[STRONG]} for b in p[:2]]
    schedule_ = schedule(index[0],index[1],720,args.seed)
    steps = (360,720)
    flags = index[1].query('stratum=="transition" and domain=="source"').index.to_numpy()[:4]
    f = root/"fit.json"
    if args.eval_only:
        fit=json.loads(f.read_text())["training"]
    else:
        fit={k: train(root,k,pristine,divisors,schedule_,args.seed,steps,flags) for k in ARMS}
    receipt=dict(code=digest(Path(__file__)),trainer=digest(HERE/"train_directions.py"),
                 model=digest(HERE/"learned_basis.py"), backbone=digest(CHECKPOINT), sources=source,
                 dependencies=dependencies(),frozen_center=STRONG, seed=args.seed, steps=list(steps),
                 fixed_scales_from=ANCHOR,fixed_scales=norms,training=fit, windows=[len(i) for i in index],
                 score_calls=0, confirmation_opened=0)
    f.write_text(json.dumps(receipt,indent=2)+"\n")
    table,diag=recheck(root,p[2:],index[2:],fit,steps)
    report(root,table,diag)
    out=root/"geometry_paired.csv"
    g=pd.read_csv(out)
    g.loc[g.reference.eq(ANCHOR),"reference"]=STRONG
    g.to_csv(out,index=False)
    receipt.update(physical_records=len(table),geometry_records=len(diag))
    (root/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--eval-only",action="store_true")
    main(p.parse_args())
