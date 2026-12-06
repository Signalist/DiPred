"""Check a legal earlier-cut fit on later observed residuals, with an explicitly supplied predecessor."""

import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired
from episode_data import Support
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool
from projected_phase import select, slices
from readout_data import VALID
from signed_transition import CUTS, gram, issued_support, offsets, operators, regularized


HERE = Path(__file__).resolve().parent
OUT = HERE/"cross"


def pair_drivers(issued):
    return torch.cat((issued[:,:,:,:,:-1],issued[:,:,:,:,1:]),dim=-1)


@torch.inference_mode()
def measure(index,data,helper):
    records=[]
    for s in slices(len(index),batch=20):
        x = data["x"][s]
        prefix = x[:,:,:16]
        u,m,e = issued_support(prefix,helper,CUTS[:2])
        uh,_,eh = issued_support(x,helper,CUTS[2:])
        a = operators(u,m,e,offsets(prefix,2),verify=s.start==0)
        known = pair_drivers(u).flatten(3,5).double()
        measured = torch.cat((e[:,:,:,:,:-1],e[:,:,:,:,1:]),dim=-1).flatten(3,5).double()
        p = torch.linalg.solve(regularized(gram(known),.08),known.transpose(-1,-2)@measured)
        conditioning = pair_drivers(uh).flatten(3,5).double()@p
        centre = conditioning.unflatten(3,(3,128))
        original,next_ = centre.split(2,dim=-1)
        previous = eh[:,:,:,0,:-1].double()
        y = eh[:,:,:,0,1:].double()
        corrected = {k:(previous-original)@v.double().unsqueeze(-3)+next_ for k,v in a.items()}
        corrected.update(previous=previous, conditioning=next_, fixed=torch.zeros_like(previous))
        tags=index.iloc[s].to_dict("records")
        for name,fit in corrected.items():
            by_lead=(y-fit).square().mean((1,2,4,5))
            en=fit.square().mean((1,2,4,5))
            dot=(fit*y).mean((1,2,4,5))
            for row, w in zip(tags,torch.stack((by_lead,en,dot),dim=-1).tolist()):
                records.extend(dict(row,lead=i,arm=name,mse=m,energy=a,alignment=b)
                               for i,(m,a,b) in enumerate(w,2))
    return pd.DataFrame(records)


def main():
    device()
    native_defaults()
    helper=Support()
    log=dict(code=digest(Path(__file__)),operator=digest(HERE/"signed_transition.py"),
             observation_cuts=[8,12],held_cut=16,held_real_previous=True,new_native_calls=0,confirmation_opened=0,
             panels={})
    for panel in ("activity","canonical"):
        if panel=="activity":
            d,index,r=select("development")
            identity=r["cache_sha"]
        else:
            d,index,identity=load_pool(VALID)
            index["stratum"]="canonical"
        evidence=measure(index,d,helper)
        assert len(evidence)==len(index)*21
        p=OUT/panel
        p.mkdir(parents=True,exist_ok=True)
        evidence.to_csv(p/"physical_leads.csv.gz",index=False)
        keys=["role","domain","file","rate","stratum","arm"]
        q=evidence.groupby(keys)[["mse","energy","alignment"]].mean().reset_index()
        q.to_csv(p/"files.csv",index=False)
        out=[]
        for (domain,stratum),g in q.groupby(["domain","stratum"]):
            checks=[("ordered",r) for r in ("previous","mispaired","motion","isotropic","conditioning","fixed")]
            for a,b in checks:
                v=paired(g[g.arm.isin((a,b))],"mse","arm",a,b)
                out.append(dict(domain=domain,stratum=stratum,arm=a,reference=b,**v))
        pd.DataFrame(out).to_csv(p/"paired.csv",index=False)
        log["panels"][panel]=dict(windows=len(index),rows=len(evidence),cache=identity)
        print("Held actual measured successor scores",panel,len(index),"windows.",flush=True)
    (OUT/"receipt.json").write_text(json.dumps(log,indent=2)+"\n")


if __name__=="__main__":
    main()
