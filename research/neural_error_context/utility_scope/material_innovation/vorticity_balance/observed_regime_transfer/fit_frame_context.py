"""Train signed support-conditioned free residual readers in matched physical frames."""
import argparse
import inspect

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from episode_data import Support
from fit_numerical import terms
from fit_signed_state import inputs as scoring_inputs,readouts,schedule
from frame_context import ARMS, SCALE, FrameReader, inputs, invert, rotate, support_raw
from regime_data import ROOT, concatenate, datasets
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_external import GZIP

OUT=ROOT/"frame"
STEPS=(160,480)


def batch_support(data):
    helper=Support()
    chunks=[support_raw(x,helper) for x in data["x"].split(8)]
    cut_count=len(chunks[0])
    support=[tuple(torch.cat(x) for x in zip(*(chunk[c] for chunk in chunks))) for c in range(cut_count)]
    return tuple(support)


def encode(p,index,raw,arm):
    x,c,h,b=(p[k][index] for k in ("x","c","h","b"))
    r=torch.as_tensor(p["rows"].iloc[index].rate.to_numpy(),device=x.device)
    packet=tuple(tuple(v[index] for v in cut) for cut in raw)
    return inputs(x,c,h,b,r,packet,arm)


def train(data,features,folder,order,seed,stamp):
    folder.mkdir(parents=True,exist_ok=True)
    note=folder/"receipt.json"
    if note.exists():
        r=read_json(note)
        assert r["definition"]==stamp and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==v for k,v in r["products"].items())
        return
    torch.manual_seed(seed)
    model=FrameReader().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.001)
    log=[]
    for j,i in enumerate(order,1):
        correction,state=model(*(v[i] for v in features))
        base=data["c"][i]
        predicted=base+correction
        if j==1:
            assert torch.equal(predicted,base)
        mse=((predicted-data["y"][i])/SCALE).square()
        optimizer.zero_grad(set_to_none=True)
        mse.mean().backward()
        g=torch.nn.utils.clip_grad_norm_(model.parameters(),1)
        state_grad=model.support_value.weight.grad.norm()
        query_grad=model.query.weight.grad.norm()
        align_grad=model.history.weight.grad.norm()
        if j==2:
            assert min(state_grad.item(),query_grad.item(),align_grad.item())>0
        optimizer.step()
        items=(mse.mean(),mse[:,:,:1].mean(),mse[:,:,:5].mean(),mse[:,:,-5:].mean(),
               correction.square().mean(),state.var(),g,state_grad,query_grad,align_grad)
        log.append([j,*torch.stack(items).detach().cpu().tolist()])
        if j in STEPS:
            torch.save(model.state_dict(),folder/f"step{j}.pt")
    assert np.isfinite(log).all()
    pd.DataFrame(log,columns=["step","mse","first","early5","late5","energy","variance","gradient",
                             "state_grad","query_grad","key_grad"]).to_csv(folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(note,dict(definition=stamp,updates=len(log),parameters=sum(v.numel() for v in model.parameters()),
        products={p.name:sha_file(p) for p in folder.iterdir() if p!=note}))


def restore(folder,step):
    f=folder/f"step{step}.pt"
    assert sha_file(f)==read_json(folder/"receipt.json")["products"][f.name]
    model=FrameReader().cuda().eval()
    model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return model


@torch.inference_mode()
def predict(net,features,center):
    return torch.cat([(c+net(*q)[0]).cpu() for q,c in zip(zip(*(v.split(8) for v in features)),center.split(8))])


def check_representation(features):
    a,key,val=features[3][0:2],features[0][0:2],features[1][0:2]
    ones=torch.ones_like(a)
    torch.testing.assert_close(invert(rotate(ones,a),a),ones,atol=3e-7,rtol=2e-6)
    model=FrameReader().cuda()
    with torch.no_grad():
        model.delta.weight.normal_()
        d,_=model(key,torch.zeros_like(val),*(q[:2] for q in features[2:]))
        assert d.count_nonzero().item()==0


def fit(seed):
    old,new,source= datasets()
    ro,rn=map(batch_support,(old,new))
    out=OUT/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    d=out/"definition.json"
    spec=dict(code=sha_file(__file__),model=sha_file(inspect.getfile(FrameReader)),sources=source,
        data_loader=sha_file(ROOT/"regime_data.py"),protocol=sha_file(ROOT/"FRAME_PROTOCOL.md"),
        seed=seed,arms=list(ARMS),folds=[list(g) for g in FOLDS],steps=list(STEPS))
    if d.exists():
        assert read_json(d)==spec
    else:
        write(d,spec)
    stamp=sha_file(d)
    scores,diag,checks,coverage=[],[],{},[]
    for fold,groups in enumerate(FOLDS):
        ids,held=fold_arrays(old["rows"].to_dict("records"),groups)
        extra,_=fold_arrays(new["rows"].to_dict("records"),groups)
        src=concatenate(old,new,ids,extra)
        raw=tuple(tuple(torch.cat((a[ids],b[extra])) for a,b in zip(left,right)) for left,right in zip(ro,rn))
        assert set(src["rows"].file).isdisjoint(old["rows"].iloc[held].file)
        counts=src["rows"].groupby(["file","rate"]).boundary.nunique()
        assert counts.eq(6).all()
        coverage.append(dict(fold=fold,training_windows=len(src["rows"]),held_windows=len(held),originals=counts.size//2))
        order=schedule(src,list(range(len(src["rows"]))),seed+fold)
        meta=scoring_inputs(old,held)
        for label,f in old["refs"].items():
            scores.extend(readouts(meta,f[held],label,0,seed,"numerical",fold))
        for arm in ARMS:
            fit_data=encode(src,slice(None),raw,arm)
            eval_data=encode(old,held,ro,arm)
            check_representation(eval_data)
            model=out/str(fold)/arm
            train(src,fit_data,model,order,seed,stamp)
            checks[str(model.relative_to(out))]=sha_file(model/"receipt.json")
            for step in STEPS:
                field=predict(restore(model,step),eval_data,old["c"][held])
                scores.extend(readouts(meta,field,arm,step,seed,"numerical",fold))
                diag.extend(terms(meta,old["c"][held].cpu(),field,arm,step,seed,fold))
            print(seed,fold,arm,"trained and scored",flush=True)
    p=pd.DataFrame(scores)
    k=["file","boundary","rate","arm","checkpoint"]
    assert p.groupby(k).lead.nunique().eq(20).all() and not p.duplicated(k+["lead"]).any()
    p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16))
        ).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(diag).to_csv(out/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(coverage).to_csv(out/"coverage.csv",index=False)
    write(out/"receipt.json",dict(definition=stamp,fits=checks,updates=len(checks)*STEPS[-1],new_native_denoises=0,
        new_confirmation_opened=0,products={f.name:sha_file(f) for f in out.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,default=42)
    fit(cli.parse_args().seed)
