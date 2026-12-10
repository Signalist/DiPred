"""Compare actual physical-loss gradients on identical admitted training windows."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from coverage_data import profiles
from differential_data import Support
from field_data import development
from fit_dynamic import setup
from fit_phase import save, trusted
from spatial_model import SpatialCorrector
from stage_refinement_fields import filestamp
import train_coverage as control


HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
PAIRED=HERE.parent/"paired_reference_training"/"results"
COMPARISONS=(("strong_first","strong_late"),("midpoint_full","strong_full"),
             ("midpoint_full","strong_first"),("midpoint_full","strong_late"))


def lists(model, strong, midpoint, fold_scale):
    parameters=tuple(model.parameters())
    names=tuple(name for name,_ in model.named_parameters())
    p,_,_=control.forward(model,strong,slice(None))
    q,_,_=control.forward(model,midpoint,slice(None))
    rs=control.risk(p-strong["target"])/fold_scale
    rw=control.risk(q-midpoint["target"])/fold_scale
    gradients={}
    losses={"strong_first":rs[:,0].mean(),"strong_late":rs[:,-5:].mean(),
            "strong_full":rs.mean(),"midpoint_full":rw.mean()}
    for name,loss in losses.items():
        keep=name in ("strong_first","strong_late")
        pieces=torch.autograd.grad(loss,parameters,retain_graph=keep)
        gradients[name]={area:torch.cat([grad.flatten() for label,grad in zip(names,pieces)
                                        if area=="all" or label.startswith("read.")])
                         .detach().double() for area in ("all","readout")}
    return gradients


def run():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    fields=dict(development(Support()))
    main,alt=fields["strong"],fields["midpoint"]
    assert torch.equal(main["truth"],alt["truth"]) and main["meta"].equals(alt["meta"])
    model=SpatialCorrector(width=16).cuda()
    table=main["meta"]
    records=[]
    verified={}
    for group in sorted(table.group.unique()):
        g=str(int(group))
        train_dir=control.OUT/g
        receipt=trusted(train_dir,"training_rows.csv")
        admitted=pd.read_csv(train_dir/"training_rows.csv").query('pool=="current"')
        assert not admitted.group.eq(group).any()
        assert not set(admitted.file)&set(table.loc[table.group.eq(group),"file"])
        roster=table.iloc[admitted.source_row][["file","group","rate","boundary"]]
        pd.testing.assert_frame_equal(roster.reset_index(drop=True),
                                      admitted[roster.columns].reset_index(drop=True),check_dtype=False)
        for optim,checkpoint_dir in (("original",train_dir/"mixed_w16"),("paired",PAIRED/g/"paired")):
            for step in control.STEPS:
                name=f"step{step}.pt"
                trusted(checkpoint_dir,name)
                weight=checkpoint_dir/name
                verified[f"{g}/{optim}/{step}"]=filestamp(weight)
                model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
                for (file,rate),rows in admitted.groupby(["file","rate"]):
                    ids=rows.source_row.to_numpy()
                    a,b=profiles(main,ids),profiles(alt,ids)
                    v=lists(model,a,b,receipt["fold_scale"])
                    for x,y in COMPARISONS:
                        for area in ("all","readout"):
                            dx,dy=v[x][area],v[y][area]
                            nx,ny=dx.norm(),dy.norm()
                            dot=dx.dot(dy)
                            assert min(nx.item(),ny.item())>0 and torch.isfinite(dot)
                            records.append(dict(fold=int(group), original=file, rate=int(rate),
                                                optimizer=optim,checkpoint=step,part=area,
                                                pairs=len(ids),a=x,b=y,norm_a=nx.item(),norm_b=ny.item(),
                                                cosine=float(dot/(nx*ny)),negative=float(dot<0)))
        print(g,"gradient geometry checked",flush=True)
    data=pd.DataFrame(records)
    assert data.cosine.abs().le(1+1e-10).all()
    assert not data.duplicated(["fold","original","rate","optimizer","checkpoint","part","a","b"]).any()
    by=["optimizer","checkpoint","part","rate","a","b"]
    flat=data.assign(norm_ratio=data.norm_a/data.norm_b)
    equal=flat.groupby(by+["original"],as_index=False)[["cosine","negative","norm_ratio"]].mean()
    summary=equal.groupby(by,as_index=False).agg(cosine=("cosine","mean"),
         negative_fraction=("negative","mean"), geometric_ratio=("norm_ratio",lambda x:np.exp(np.log(x).mean())),
         files=("original","nunique"))
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT/"raw_gradients.csv",index=False)
    summary.to_csv(OUT/"summary.csv",index=False)
    save(OUT,code=filestamp(__file__),data=main["hash"],weights=verified,folds=table.group.nunique(),
         rows=len(data),training_updates=0,new_native_denoises=0,new_confirmation_opened=0)
    print(summary.query('checkpoint==384 and part=="all"').round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
