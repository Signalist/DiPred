"""Matched file-level cross fitting of the two strong point endpoints."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from balance_leads import risks
from fit_anchor_factor import KEY, OUT as ANCHORS, design, registry
from fit_material import banks, set_device
from kinematics_data import digest
from learned_basis import HISTORY
from neural_frozen_archive import require
from physical_metrics import rows
from residual_neural import STRONG, Corrector, assemble, batches, slice_fields
from tangent_blend import (ANCHOR, HERE, SEED, basis, endpoints, orthogonal, report, test_selection,
                           train)

OUT=HERE/"crossfit"
MODES=("native_recurrent","history_recurrent","displaced_recurrent")


def select_fields(d,index):
    return {k:v[index] for k,v in d.items()}


def fitting_scale(center,y,idx):
    s=risks(center,y,idx)
    mean=s.mean(1)
    w=s.clip(lower=1e-9).pow(-.5)
    w=w.div(w.mean(1),axis=0)
    return (torch.tensor(mean.reindex(idx.rate).to_numpy(),device="cuda",dtype=torch.float32),
            torch.tensor(w.reindex(idx.rate).to_numpy(),device="cuda",dtype=torch.float32))


def endpoint_fit(f,center,truth,kind,sched,scale,w,dir_):
    torch.manual_seed(SEED)
    m=Corrector().cuda()
    states=[]
    digest_batches=hashlib.sha256()
    for i,order in enumerate((sched[:360],sched[360:])):
        opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.0005)
        for j,ii in enumerate(order,1):
            digest_batches.update(ii.astype(np.int64).tobytes())
            d,_=m(*slice_fields(f,ii),kind)
            yhat=center[ii]+d
            if i==0 and j==1:
                assert torch.equal(yhat,center[ii])
            loss=(yhat-truth[ii]).square().mean((1,3,4))
            risk=loss if i==0 else loss*w[ii]
            objective=(risk/scale[ii,None]).mean()
            opt.zero_grad(set_to_none=True)
            objective.backward()
            grad=torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
            opt.step()
            with torch.no_grad():
                v=torch.stack((objective,loss.mean(),loss[:,0].mean(),loss[:,-5:].mean(),grad)).cpu().tolist()
            assert np.isfinite(v).all()
            states.append(v)
    name=dir_/f"{kind}.pt"
    torch.save(m.state_dict(),name)
    pd.DataFrame(states,columns=["objective","mse","first_mse","late5","gradient"]).to_csv(
        dir_/f"{kind}_training.csv",index_label="update0")
    return m.eval(),dict(sha256=digest(name),batch_sha256=digest_batches.hexdigest(),updates=len(sched))


@torch.inference_mode()
def predict(m,fx,key):
    n=len(fx[0])
    return torch.cat([m(*(v[i:i+12] for v in fx),key)[0] for i in range(0,n,12)])


def reconstruct(f,fi,d,scale,w):
    assert len(fi)==224 and fi.file.nunique()==28
    names=sorted(fi.file.unique(),key=lambda k:hashlib.sha256(k.encode()).hexdigest())
    split={name:i%4 for i,name in enumerate(names)}
    fold=fi.file.map(split).to_numpy()
    pd.DataFrame(sorted(split.items()),columns=["file","fold"]).to_csv(OUT/"file_folds.csv",index=False)
    ledgers={}
    saved={}
    for number in range(4):
        identifier=np.flatnonzero(fold!=number)
        selected=fi.iloc[identifier].reset_index(drop=True)
        assert selected.file.nunique()==21 and len(selected)==168
        assert set(selected.file).isdisjoint({k for k,v in split.items() if v==number})
        schedule=[identifier[a] for a in batches(selected,720,SEED)]
        path=OUT/f"excluded_{number}"
        path.mkdir(exist_ok=True)
        q={}
        receipt={}
        for key,base in (("native_recurrent",STRONG),("history_recurrent",HISTORY)):
            net,entry=endpoint_fit(d[key],f[base],f["y"],key,schedule,scale,w,path)
            q[key]=f[base]+predict(net,d[key],key)
            receipt[key]=entry
        saved[number]=q
        ledgers[str(number)]=dict(excluded_originals=sorted(set(fi.file)-set(selected.file)),
                                  weights=receipt,used_originals=21,used_windows=len(selected))
        print("Completed both point endpoints excluding fold",number,flush=True)
    result={}
    for trial,offset in (("held_original",0),("included_original",1)):
        pair={k:torch.empty_like(f[HISTORY]) for k in ("native_recurrent","history_recurrent")}
        for fold_no in range(4):
            ix=np.flatnonzero(fold==fold_no)
            for arm in pair:
                pair[arm][ix]=saved[(fold_no+offset)%4][arm][ix]
        b,h=(pair[k] for k in ("native_recurrent","history_recurrent"))
        result[trial]=((b+h)*.5,basis(b,h))
    return result,ledgers


@torch.inference_mode()
def test(index,data,y,ep,trained,label):
    _,_,center,axis=ep
    meta=index[list(KEY)].to_dict("records")
    all_=[]
    all_.extend(rows(meta,ANCHOR,center,y,center))
    for (method,arm),spec in trained.items():
        root=OUT/method
        m=Corrector().cuda().eval()
        path=root/f"{arm}_720.pt"
        assert spec["weights"]["720"]==digest(path)
        m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        x=predict(m,data[arm],arm)
        delta=orthogonal(x,axis)
        tag=method+"_"+arm
        all_.extend(rows(meta,tag,center+delta,y,center))
    output=pd.DataFrame(all_)
    assert not output.duplicated([*KEY,"arm","lead"]).any()
    assert output.groupby([*KEY,"arm"]).lead.size().eq(20).all()
    print("Scored",label,len(output),"cross-fit physical leads.",flush=True)
    return output.assign(panel=label)


def summarize(frame):
    frame.to_csv(OUT/"physical_leads.csv.gz",index=False)
    q=frame.assign(first=frame.mse.where(frame.lead.eq(1)),early5=frame.mse.where(frame.lead.le(5)),
                   late5=frame.mse.where(frame.lead.ge(16)))
    scores=("mse","first","early5","late5","dynamic","lag1","lag4","mean_field","energy","dot")
    keys=["panel","rate","role","domain","file","arm"]
    f=q.groupby(keys)[list(scores)].mean().reset_index()
    f.to_csv(OUT/"files.csv",index=False)
    evidence=[]
    core="held_original_native_recurrent"
    other="included_original_native_recurrent"
    compare={core:(other,ANCHOR,"held_original_history_recurrent","held_original_displaced_recurrent"),
             other:(ANCHOR,"included_original_history_recurrent","included_original_displaced_recurrent")}
    for (panel,rate),g in f.groupby(keys[:2]):
        for model,refs in compare.items():
            for ref in refs:
                s=g[g.arm.isin((model,ref))]
                for m in scores[:8]:
                    answers=paired(s,m,"arm",model,ref)
                    evidence.append(dict(panel=panel,rate=rate,arm=model,reference=ref,metric=m,**answers))
    pd.DataFrame(evidence).to_csv(OUT/"paired.csv",index=False)


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    archived=json.loads((ANCHORS/"receipt.json").read_text())
    p,ix,_=banks()
    (f,fi),(v,vi)=assemble(p,ix)
    v,vi=test_selection(v,vi)
    inp=design(f)
    dev_inp=design(v)
    scale,w=fitting_scale(f[STRONG],f["y"],fi)
    options,endpoint_receipt=reconstruct(f,fi,inp,scale,w)
    _,_,base_mean,_=endpoints(f,archived)
    held_scale=risks(base_mean,f["y"],fi).mean(1)
    scale2=torch.tensor(held_scale.reindex(fi.rate).to_numpy(),device="cuda",dtype=torch.float32)
    schedule=batches(fi,720,SEED)
    trained={}
    for label,(center,direction) in options.items():
        folder=OUT/label
        folder.mkdir(exist_ok=True)
        for arm in MODES:
            trained[label,arm]=train(arm,inp[arm],center,f["y"],direction,scale2,schedule,folder)
    val=test(vi,dev_inp,v["y"],endpoints(v,archived),trained,"source_held")
    extra,xi,old,path,sha=registry()
    truth=torch.load(require(path,sha),map_location="cpu",weights_only=False)
    for k in KEY:
        assert xi[k].tolist()==[r[k] for r in truth["rows"]]
    assert set(xi.file).isdisjoint(set(fi.file))
    ext=test(xi,design(extra),truth["y"].cuda(),endpoints(extra,archived,old),trained,"registered_replay")
    summarize(pd.concat((val,ext),ignore_index=True))
    stamp=dict(code=digest(Path(__file__)),source_receipt=digest(HERE/"records"/"receipt.json"),
               anchor_factor_receipt=digest(ANCHORS/"receipt.json"),endpoints=endpoint_receipt,
               fitted_heads={f"{k[0]}:{k[1]}":v for k,v in trained.items()},seed=SEED,
               same_eval_anchor=True,
               score_rows=len(val)+len(ext),independent_confirmation_opened=0,native_calls=0)
    (OUT/"receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")
    print("Verified equal endpoint capacity across four file folds and split validation.",flush=True)


if __name__=="__main__":
    main()
