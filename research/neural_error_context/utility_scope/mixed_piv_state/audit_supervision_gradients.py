"""Measure local mixed-supervision gradient compatibility in eligible training groups."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_mixed_piv import CONTROLLED, HERE, OUT as MIXED, numeric_model, weights
from fit_phase import GZIP, save, trusted
from fit_split_state import prepare
from issue_anchor import data
from kinematics_data import digest
from numeric_resample import roster
from piv_bridge import SPLITS, loaded_bridge
from split_field_net import StateCorrector

OUT=HERE/"supervision_gradients"
SEED=42
ARM="one_native"


def norms(a,b):
    a,b=a.double(),b.double()
    a2,b2=(a.square().sum().item(),b.square().sum().item())
    dot=a.dot(b).item()
    assert min(a2,b2)>0
    return dict(cosine=dot/(a2*b2)**.5,numeric_norm=a2**.5,measured_norm=b2**.5,
                slope_numeric_at_equal_mix=(a2+dot)/(2*a2),slope_measured_at_equal_mix=(b2+dot)/(2*b2))


def grouped(net,p,y,w,meta,parameters):
    stock={}
    for (rate,group,name), rows in meta.groupby(["rate","group","file"]):
        ids=torch.as_tensor(rows.index.to_numpy(),device=y.device)
        point,_,_ =net(p,ids,ARM)
        loss=((point-y[ids]).square().mean((1,2,3,4))/w[ids]).mean()
        gradient=torch.autograd.grad(loss,tuple(v for _,v in parameters))
        paths={}
        for (key,_),v in zip(parameters,gradient):
            assert v.isfinite().all()
            paths.setdefault(key.split(".")[0],[]).append(v.detach().flatten())
        paths={k:torch.cat(v) for k,v in paths.items()}
        paths["full"]=torch.cat(tuple(paths.values()))
        stock[int(rate),int(group),name]=paths
    return stock


def summarize(numeric,measured,meta,vectors,pairs):
    for rate in (1,2):
        training = tuple({k:p for k,p in q.items() if k[0]==rate} for q in (numeric,measured))
        shared=set(k[1] for k in training[0])&set(k[1] for k in training[1])
        assert len(shared)>=2
        for group in sorted(shared):
            left,right=tuple({k[2]:p for k,p in q.items() if k[1]==group} for q in training)
            for name,a in left.items():
                for p,b in right.items():
                    for layer in a:
                        pairs.append(dict(**meta,rate=rate,group=group,numeric_original=name,measured_original=p,
                                          layer=layer,**norms(a[layer],b[layer])))
        for layer in next(iter(numeric.values())):
            means=[]
            for q in training:
                group_means=[]
                for group in shared:
                    vectors_=torch.stack([p[layer] for k,p in q.items() if k[1]==group])
                    group_means.append(vectors_.mean(0))
                means.append(torch.stack(group_means).mean(0))
            vectors.append(dict(**meta,rate=rate,layer=layer,shared_reynolds_groups=len(shared),**norms(*means)))


def run():
    setup()
    r,raw,stamp=data("source")
    numeric=roster(r)
    vectors,pairs,identities=[],[],{}
    for fold in range(4):
        p,y,w,_,allowed,_,parents=prepare(r,raw,stamp,fold)
        n=numeric.iloc[allowed]
        n=n[n.domain.eq(CONTROLLED)]
        measured,pm,ym,_,ref=loaded_bridge(fold)
        m=measured[measured.panel.eq("source_new")&~measured.group.isin(SPLITS[fold])]
        mw,_=weights(measured,pm,ym,m.index.to_numpy())
        refs={"numeric":numeric_model(SEED,fold,ARM),"mixed":MIXED/str(SEED)/str(fold)/"full"/ARM}
        identities[str(fold)]={"numeric_source":parents,"measured_source":ref}
        for name,folder in refs.items():
            ck=folder/"step1440.pt"
            trusted(folder,ck.name)
            identities[str(fold)][name]=digest(ck)
            net=StateCorrector().cuda().eval()
            net.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True))
            params=list(net.named_parameters())
            normal=grouped(net,p,y,w,n,params)
            transfer=grouped(net,pm,ym,mw,m,params)
            summarize(normal,transfer,dict(fold=fold,checkpoint_arm=name),vectors,pairs)
            print(fold,name,"audited",flush=True)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(vectors).to_csv(OUT/"mean_gradient.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUT/"original_pairs.csv.gz",index=False,compression=GZIP)
    save(OUT,code=digest(Path(__file__)),source=stamp,arch=ARM,seed=SEED,checkpoints=identities,
         true_future_is_offline_training_supervision=True,new_native_denoises=0,new_confirmation_opened=0,
         update_steps=0)


if __name__=="__main__":
    run()
