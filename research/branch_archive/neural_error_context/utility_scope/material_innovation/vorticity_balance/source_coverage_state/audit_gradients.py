"""Measure gradient disagreement across geometries and physical lead ranges."""
from collections import Counter

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from coverage_data import Banks
from fit_coverage import STEPS,choose
from fit_isolated_first import IsolatedState,OUT as ISOLATED,SPEC as ISOLATED_SPEC,prior_inputs
from fit_strong_anchor import ANCHOR,OUT as STRONG,SPEC as STRONG_SPEC,inputs
from prepare_coverage import ROOT
from ridge_data import SCALE
from rotating_model import RotatingState
from run_innovations import read_json
from train_prefix import configure

OUT=ROOT/"gradient_audit"
ARMS=((ANCHOR,RotatingState,STRONG/"broad/parallel",STRONG_SPEC),
      ("prior_final",IsolatedState,ISOLATED/"prior_final/isolated/42/parallel",ISOLATED_SPEC))


def combine(parts,weights):
    return sum(v*weights[k] for k,v in parts.items())


def cosine(a,b):
    return float((a@b)/(a.norm()*b.norm()).clamp_min(1.e-20))


def flatten(values):
    return torch.cat([v.detach().reshape(-1) for v in values]).cpu().double()


def estimate(m,bank,target,table):
    parts={}
    parameters=tuple(m.parameters())
    for domain,group in table.groupby("domain"):
        total=group.file.nunique()
        file_counts=group.file.value_counts().to_dict()
        ids=group.index.to_list()
        first=[]
        tail=[]
        losses=torch.zeros(2,dtype=torch.float64)
        for i in range(0,len(ids),8):
            batch=ids[i:i+8]
            x,center,y=choose(bank,"parallel",batch,target)
            corrected=center+m(*x,"parallel")[0]
            e=((corrected-y)/SCALE).square().mean((1,3,4))
            weights=torch.tensor([1/(total*file_counts[k]) for k in table.loc[batch,"file"]],device="cuda",dtype=e.dtype)
            a=(e[:,0]*weights).sum()
            b=(e[:,1:].mean(1)*weights).sum()
            first.append(flatten(torch.autograd.grad(a,parameters,retain_graph=True)))
            tail.append(flatten(torch.autograd.grad(b,parameters)))
            losses+=torch.stack((a,b)).detach().cpu()
        x,z=sum(first),sum(tail)
        parts[domain]=(x,z,(x+19*z)/20,losses)
    return parts


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    banks=Banks()
    features={ANCHOR:inputs(banks,read_json(STRONG_SPEC)),"prior_final":prior_inputs(banks,ISOLATED_SPEC)}
    train=banks.panels["train"][0]
    rows=[]
    comparisons=[]
    for anchor,cls,path,spec in ARMS:
        proof=read_json(path/"receipt.json")
        assert proof["binding"]==sha_file(spec)
        order=read_json(path/"order.json")
        counts=Counter(train.loc[[i for batch in order for i in batch],"domain"])
        shares={k:v/sum(counts.values()) for k,v in counts.items()}
        for step in STEPS:
            w=path/f"step{step}.pt"
            assert sha_file(w)==proof["products"][w.name]
            m=cls().cuda().eval()
            m.load_state_dict(torch.load(w,map_location="cuda",weights_only=True))
            grad={}
            for split,(table,x,_) in banks.panels.items():
                grad[split]=estimate(m,features[anchor][split],x["y"],table)
            trained=grad["train"]
            overall={k:v[2] for k,v in trained.items()}
            g=combine(overall,shares)
            equal=combine(overall,{k:1/len(overall) for k in overall})
            for split,domains in grad.items():
                for domain,(a,b,f,l) in domains.items():
                    rows.append(dict(anchor=anchor,checkpoint=step,split=split,domain=domain,train_share=shares[domain],
                                     grad_first=float(a.norm()),grad_tail=float(b.norm()),grad_full=float(f.norm()),
                                     early_tail_cosine=cosine(a,b),pooled_cosine=cosine(f,g),equal_cosine=cosine(f,equal),
                                     pooled_dot=float(f@g),equal_dot=float(f@equal),first_mse=float(l[0])*SCALE**2,
                                     tail_mse=float(l[1])*SCALE**2))
                    for other,p in trained.items():
                        comparisons.append(dict(anchor=anchor,checkpoint=step,split=split,domain=domain,
                                                train_domain=other,cosine=cosine(f,p[2])))
            print(anchor,step,"observed gradients",flush=True)
    pd.DataFrame(rows).to_csv(OUT/"geometry.csv",index=False)
    pd.DataFrame(comparisons).to_csv(OUT/"cross_geometry.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"GRADIENT_AUDIT.md"),
          fits={a:sha_file(p/"receipt.json") for a,_,p,_ in ARMS},updates=0,new_native_denoises=0,
          products={p.name:sha_file(p) for p in OUT.glob("*.csv")}))


if __name__=="__main__":
    main()
