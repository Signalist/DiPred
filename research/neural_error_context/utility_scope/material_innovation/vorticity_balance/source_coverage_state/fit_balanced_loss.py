"""Change only source supervision weights for the archived parallel heads."""
from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from coverage_data import Banks
import fit_coverage as core
from fit_isolated_first import IsolatedState,OUT as ISOLATED,SPEC as ISOLATED_SPEC,prior_inputs
from fit_strong_anchor import ANCHOR,OUT as STRONG,SPEC as STRONG_SPEC,inputs
from prepare_coverage import ROOT
from ridge_data import SCALE
from rotating_model import PAIRS,RotatingState
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"balanced_fit"
SPEC=ROOT/"balanced_fit_definition.json"
BASES=((ANCHOR,RotatingState,STRONG/"broad/parallel"),
       ("prior_final",IsolatedState,ISOLATED/"prior_final/isolated/42/parallel"))


def refit(cls,bank,target,order,weights,folder):
    folder.mkdir(exist_ok=True)
    torch.manual_seed(42)
    m=cls().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0007,weight_decay=1e-4)
    metrics=[]
    for step,i in enumerate(order,1):
        x,base,y=core.choose(bank,"parallel",i,target)
        d,z,_,_=m(*x,"parallel")
        if step==1:
            assert not d.count_nonzero()
        e=((base+d-y)/SCALE).square()
        weighted=(e.mean((1,2,3,4))*weights[i].cuda()).mean()
        opt.zero_grad(set_to_none=True)
        weighted.backward()
        g=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        p=m.dynamics.weight.grad
        if step==2:
            assert min(p[:PAIRS].norm(),p[PAIRS:].norm(),m.initial.weight.grad.norm())>0.
        opt.step()
        metrics.append([float(x) for x in (step,weighted,e.mean(),e[:,:,:1].mean(),e[:,:,:5].mean(),e[:,:,-5:].mean(),
                                           g,p[:PAIRS].norm(),p[PAIRS:].norm(),z.var(),d.square().mean())])
        if step in core.STEPS:
            torch.save(m.state_dict(),folder/f"step{step}.pt")
    t=pd.DataFrame(metrics,columns=["step","weighted_mse","scaled_mse","first","early5","late5","gradient","phase_gradient",
                                   "decay_gradient","state_var","increment_energy"])
    assert not t.isna().any().any()
    t.to_csv(folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(folder/"receipt.json",dict(binding=sha_file(SPEC),updates=len(order),parameters=sum(p.numel() for p in m.parameters()),
          products={p.name:sha_file(p) for p in folder.iterdir() if p.name!="receipt.json"}))


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    spec=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"BALANCED_LOSS.md"),source=sha_file(ROOT/"coverage_source.json"),
              original_fits={a:sha_file(b/"receipt.json") for a,_,b in BASES},seed=42)
    if SPEC.exists():
        assert read_json(SPEC)==spec
    else:
        write(SPEC,spec)
    data=Banks()
    features={ANCHOR:inputs(data,read_json(STRONG_SPEC)),"prior_final":prior_inputs(data,ISOLATED_SPEC)}
    tr,raw,archive=data.panels["train"]
    held,held_raw,_=data.panels["held"]
    meta=held.to_dict("records")
    for r in meta:
        r["actual_dt_s"]=r.get("dt",float("nan"))
        r["source_equivalent_dt_s"]=r["actual_dt_s"]
        r["case"]=str(r["group"])
        for k in ("dt","boundary"):
            if pd.isna(r.get(k)):
                r.pop(k,None)
    target=held_raw["y"]
    table=SimpleNamespace(rows=meta,target=target,mask=torch.ones_like(target[:,0],dtype=torch.bool))
    core.DEFINITION=SPEC
    outputs=[]
    fits={}
    for anchor,cls,path in BASES:
        exact=read_json(path/"order.json")
        assert len(exact)==640
        normalized=tr.assign(mse=(raw["y"]-archive[anchor]).square().mean((1,2,3,4)).numpy())
        scale=normalized.groupby(["domain","file"]).mse.mean().groupby(level=0).mean()
        weight=scale.pow(-.5)
        source_weights=torch.as_tensor(tr.domain.map(weight).to_numpy(),dtype=torch.float32)
        z=source_weights[torch.as_tensor(exact)].mean()
        source_weights/=z
        root=OUT/anchor
        root.mkdir(exist_ok=True)
        pd.DataFrame(dict(frozen_train_mse=scale,weight=weight/float(z))).to_csv(root/"weights.csv")
        refit(cls,features[anchor]["train"],raw["y"],exact,source_weights,root)
        fits[anchor]=sha_file(root/"receipt.json")
        core.RotatingState=cls
        for step in core.STEPS:
            y,_=core.score_fit("held","parallel",root,target,features[anchor]["held"],meta,step,42)
            outputs.extend(dict(x,anchor=anchor) for x in core.records(table,y,"broad","balanced",step,42))
        print(anchor,"completed and scored",flush=True)
    q=pd.DataFrame(outputs)
    keys=["domain","file","rate","origin","member","anchor","checkpoint"]
    assert not q.duplicated([*keys,"lead"]).any() and q.groupby(keys).lead.nunique().eq(20).all()
    q=q.assign(first=q.mse.where(q.lead.eq(1)),early5=q.mse.where(q.lead.le(5)),late5=q.mse.where(q.lead.ge(16)))
    output=OUT/"physical_leads.csv.gz"
    q.to_csv(output,index=False,compression=GZIP)
    write(OUT/"receipt.json",dict(definition=sha_file(SPEC),fits=fits,rows=len(q),updates=1280,new_native_denoises=0,
          products={output.name:sha_file(output)}))


if __name__=="__main__":
    main()
