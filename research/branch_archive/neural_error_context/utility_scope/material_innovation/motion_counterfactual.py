"""A capacity-matched sign reversal of the hidden spatial transport."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from fit_material import banks, fixed_scales, inputs, output, set_device
from fit_modal import schedule
from kinematics_data import digest
from material import ANCHOR, HERE, Innovation
from physical_metrics import rows

MODE="native_material"
NAME="opposite_motion"


def modified_features(data,i):
    a,b,geom,s=inputs(data,i,MODE)
    return a,b,-geom,s


def fit(destination,pools,indexes,draws,seed):
    torch.manual_seed(seed)
    unit=fixed_scales(pools[0],indexes[0])
    u=[torch.as_tensor(i.domain.map(unit).to_numpy(),dtype=torch.float32,device="cuda") for i in indexes]
    head=Innovation().cuda()
    optimizer=torch.optim.AdamW(head.parameters(),lr=.0015,weight_decay=.0005)
    hashes={}
    trace=[]
    id_hash=hashlib.sha256()
    for step,selection in enumerate(draws,1):
        f=[torch.cat(v) for v in zip(*(modified_features(data,ix) for data,ix in zip(pools,selection)))]
        center,truth=[torch.cat([data[k][ix] for data,ix in zip(pools,selection)]) for k in (ANCHOR,"y")]
        units=torch.cat([v[ix] for v,ix in zip(u,selection)])
        for ix in selection:
            id_hash.update(ix.astype(np.int64).tobytes())
        d,state,src=output(head,f,MODE)
        loss3=(center+d-truth).square().mean((1,3,4))
        objective=(loss3.mean(1)/units).mean()
        if step==1:
            assert torch.equal(center,center+d)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        grad=torch.nn.utils.clip_grad_norm_(head.parameters(),3.)
        if step==3:
            assert float(head.state.weight.grad.norm())>0
        optimizer.step()
        with torch.no_grad():
            track=torch.stack((objective,grad,state.var(dim=1).mean(),src.var(dim=1).mean(),d.square().mean(),
                               loss3.mean(),loss3[:,0].mean(),loss3[:,:5].mean(),loss3[:,-5:].mean())).cpu().tolist()
        assert np.isfinite(track).all()
        trace.append([step,*track])
        if step in (360,720):
            path=destination/f"{NAME}_{step}.pt"
            torch.save(head.state_dict(),path)
            hashes[str(step)]=digest(path)
            print(NAME,step,track[5],flush=True)
    pd.DataFrame(trace,columns=("step","loss","gradient","state_variance","forcing_variance","correction_energy",
                                "mse","first","early5","late5")).to_csv(destination/"training.csv",index=False)
    return hashes,id_hash.hexdigest(),sum(p.numel() for p in head.parameters())


@torch.inference_mode()
def score(destination,pools,indexes,hashes):
    score=[]
    for step,sha in hashes.items():
        path=destination/f"{NAME}_{step}.pt"
        assert digest(path)==sha
        model=Innovation().cuda().eval()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        for data,index in zip(pools,indexes):
            values=[]
            for i in range(0,len(index),12):
                ids=np.arange(i,min(len(index),i+12))
                f=modified_features(data,ids)
                center=data[ANCHOR][ids]
                d,*_=output(model,f,MODE)
                values.extend(rows(index.iloc[ids].to_dict("records"),NAME,center+d,data["y"][ids],center))
            score.append(pd.DataFrame(values).assign(checkpoint=int(step)))
    return pd.concat(score,ignore_index=True)


def compare(raw,reference):
    measures=("mse","dynamic","lag1","lag4","mean_field")
    keys=["panel","checkpoint","domain","stratum","role","rate","file","arm"]
    target=raw.groupby(keys)[list(measures)].mean().reset_index()
    full=pd.concat((target,reference[reference.arm.isin((MODE,"native_fixed","native_parallel"))]),ignore_index=True)
    scores=[]
    for ids,data in full.groupby(keys[:4]):
        for ref in (NAME,"native_fixed","native_parallel"):
            for metric in measures:
                p=paired(data[data.arm.isin((MODE,ref))],metric,"arm",MODE,ref)
                if p:
                    scores.append(dict(zip(keys[:4],ids),reference=ref,metric=metric,**p))
    return pd.DataFrame(scores)


def main(root):
    set_device()
    pools,indexes,upstream=banks()
    root.mkdir(exist_ok=True,parents=True)
    seed=42
    draws=schedule(indexes[0],indexes[1],720,seed)
    hashes,ledger,params=fit(root,pools[:2],indexes[:2],draws,seed)
    result=score(root,pools[2:],indexes[2:],hashes)
    result.to_csv(root/"physical_leads.csv.gz",index=False)
    rec=dict(code=digest(Path(__file__)),model=digest(HERE/"material.py"),upstream=upstream,seed=seed,
             updates=len(draws),same_batch_fingerprint=ledger,parameters=params,weights=hashes,rows=len(result),
             only_hidden_displacement_flipped=True,native_calls=0,confirmation_opened=0)
    (root/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")


def paired_report(root,prior):
    rec=json.loads((root/"receipt.json").read_text())
    native=json.loads((prior/"receipt.json").read_text())
    assert rec["same_batch_fingerprint"]==native["training"][MODE]["identical_blocks_sha"]
    assert rec["parameters"]==native["training"][MODE]["parameters"]
    original=pd.read_csv(prior/"files.csv.gz")
    learned=pd.read_csv(root/"physical_leads.csv.gz",low_memory=False)
    compare(learned,original).to_csv(root/"paired.csv",index=False)
    print("Matched reversal controls with identical training schedule and parameters.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE/"motion_control")
    p.add_argument("--prior",type=Path,default=HERE/"replication"/"42")
    p.add_argument("--pair-only",action="store_true")
    a=p.parse_args()
    if not a.pair_only:
        main(a.root)
    else:
        paired_report(a.root,a.prior)
