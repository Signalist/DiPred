"""Deploy the same field increment on the already fitted legal selector."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from block_data import HERE, assemble
from build_relative_source import encode
from fit_block_state import OUT as HIGH, SEEDS
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from fit_shear_transfer import OUT as SHEAR, features
from fit_slow_state import OUT as SLOW, eval_arm
from kinematics_data import digest
from replay_relative_endpoints import OUT as PRIOR, read_model
from slow_state import SLOW_ARMS, SlowHead, slow_pack
from state_head import BlockHead, forecast

OUT = HERE/"anchor_replay"
ARM = "signed_recurrent"


@torch.inference_mode()
def selector(rows,fields,points,anchor,previous):
    net,names,center,scale = read_model("signed")
    h,n = (z.cuda() for z in points)
    description,_ = features("aligned",fields,rows,anchor)
    z = pd.DataFrame(encode(fields["x"],description,n,h))
    x = torch.tensor(z[names].to_numpy(np.float32))
    w = net(((x-center)/scale).tanh()).flatten()
    check = previous.loc[rows.input_sha256].to_numpy()
    np.testing.assert_allclose(w.numpy(),check,rtol=4e-5,atol=3e-6)
    return (h+w.cuda()[:,None,None,None,None]*(n-h)).cpu()


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    _,held,alpha,_,identity = assemble()
    frozen = json.loads((SHEAR/"42"/"definition.json").read_text())["anchor"]
    trusted(PRIOR,"physical_leads.csv.gz")
    prior = pd.read_csv(PRIOR/"physical_leads.csv.gz",low_memory=False).query('arm=="signed" and seed==42')
    previous = prior.groupby("input_sha256").weight.mean()
    baseline = []
    prepared = []
    for rows,fields,points in held:
        p = slow_pack(rows,fields,points,alpha)
        alternate = selector(rows,fields,points,frozen,previous)
        prepared.append((rows,fields,p,alternate))
        check = (fields["y"]-alternate).square().mean((1,2,3,4)).numpy()
        from_raw = prior.groupby("input_sha256").mse.mean().loc[rows.input_sha256].to_numpy()
        np.testing.assert_allclose(check,from_raw,atol=1e-8,rtol=3e-5)
        output_rows(baseline,rows,"signed_selector",0,42,alternate,fields["y"],alternate)
    base = pd.DataFrame(baseline)
    base.to_csv(OUT/"selector_physical_leads.csv.gz",index=False,compression=GZIP)
    comparisons,verify,digests = [],[],{}
    for seed in SEEDS:
        archives = {name:SLOW/str(seed)/name for name in SLOW_ARMS}
        archives[ARM] = HIGH/str(seed)/ARM
        digests[seed] = {name:digest(path/"receipt.json") for name,path in archives.items()}
        for name,path in archives.items():
            trusted(path,"step480.pt")
            for rows,fields,features,pred in prepared:
                dims = features.high.phase.shared.shape[1]
                model = (BlockHead(dims) if name==ARM else SlowHead(dims)).cuda().eval()
                model.load_state_dict(torch.load(path/"step480.pt",map_location="cpu",weights_only=True))
                base = features.anchor.cpu()
                shift = (forecast(model,features.high,ARM).cpu()-base) if name==ARM else eval_arm(model,features,name)[1]
                target = fields["y"]
                reduction_a = ((target-base).square()-(target-base-shift).square()).mean((1,2,3,4)).numpy()
                reduction_b = ((target-pred).square()-(target-pred-shift).square()).mean((1,2,3,4)).numpy()
                np.testing.assert_allclose(reduction_a,reduction_b,atol=3e-8,rtol=2e-4)
                verify.append(rows[["domain","panel","file","member","origin","rate","input_sha256"]].assign(
                    arm=name,seed=seed,gain_fixed=reduction_a,gain_adaptive=reduction_b))
                output_rows(comparisons,rows,name,480,seed,pred+shift,target,pred)
    pd.concat(verify,ignore_index=True).to_csv(OUT/"risk_identity.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(comparisons).to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(OUT,data=identity,code=digest(Path(__file__)),protocol=digest(HERE/"ANCHOR_TRANSFER.md"),
         prior=digest(PRIOR/"receipt.json"),fits=digests,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    run()
