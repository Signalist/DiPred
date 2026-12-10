"""Train an observed error-state increment on a frozen coverage-matched direct correction."""
import argparse
import itertools

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from episode_data import Support
from excitation_data import LOAD_FIELDS,ROOT,catalog,indices,partition
from fit_excitation_coverage import OUT as FIT,STEPS,extended,pick,prep
from fit_numerical import terms
from fit_operator import predict,restore as restore_field,train_model
from fit_signed_state import inputs,readouts,schedule
from frame_context import support_raw
from regime_data import CENTER,HISTORY
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_external import GZIP
from signed_state_model import COMMON_SCALE,SignedState,prepare

OUT=ROOT/"state"
ANCHOR="frozen_broad_field"
CONTROLS={"recurrent_signed":("signed","signed"),"parallel_signed":("signed","parallel"),
          "recurrent_magnitude":("magnitude","signed"),"recurrent_mismatch":("misaligned","signed"),
          "added_direct":("no_support","parallel")}


def build_cases(scope):
    cases={}
    for q in scope:
        rows=q["rows"]
        names=list(sorted(rows.group.unique()))
        counts=rows[["file","group"]].drop_duplicates().groupby("group").file.count()
        assert len(names)==4
        pool=[(list(a),sorted(set(names)-set(a))) for a in itertools.combinations(names,2)]
        choice=min(pool,key=lambda z:abs(counts[z[0]].sum()-counts[z[1]].sum()))
        cases.update({int(n):i for i,chunk in enumerate(choice) for n in chunk})
    return cases


def crossfit(train,fold,seed,root,stamp):
    groups=build_cases((train,))
    out=torch.empty_like(train["c"])
    fitted={}
    rows=[]
    for fit_part in (0,1):
        k=train["rows"].group.map(groups).to_numpy()==fit_part
        fit=np.flatnonzero(k).tolist()
        hold=np.flatnonzero(~k).tolist()
        assert min(len(fit),len(hold))>0
        assert set(train["rows"].iloc[fit].group).isdisjoint(train["rows"].iloc[hold].group)
        sequence=schedule(train,fit,seed+fold)
        target=root/f"inner{fit_part}"
        train_model(train,"solve_blank",seed,sequence,target,stamp,False)
        reader=restore_field(target,STEPS[-1],False)
        out[hold]=predict(reader,train,hold,"solve_blank").cuda()
        fitted[f"inner{fit_part}"]=sha_file(target/"receipt.json")
        rows.extend(dict(fold=fold,inner=fit_part,file=p.actual_file,group=int(p.group),role=role)
                    for role,idx in (("fit",fit),("crossfit_query",hold))
                    for p in train["rows"].iloc[idx].drop_duplicates("actual_file").itertuples(index=False))
    assert out.isfinite().all()
    return out,fitted,rows


@torch.no_grad()
def error_cues(x):
    helper=Support()
    return torch.cat([torch.cat([values[2] for values in support_raw(block,helper)],dim=2) for block in x.split(8)])


def feats(p,ii,center,error,arm):
    x,b,h=(p[k][ii] for k in ("x","b","h"))
    rates=torch.as_tensor(p["rows"].iloc[ii].rate.to_numpy(),device=x.device)
    return prepare(x,center,b,h,error[ii],rates,CONTROLS[arm][0])


def prediction(net,q,arm):
    p,s=net(*q,CONTROLS[arm][1])
    if arm!="added_direct":
        x,e,t,z=q
        base,_=net(x,torch.zeros_like(e),t,z,CONTROLS[arm][1])
        p=p-base
    return p,s


def train(q,arm,a,target,order,folder,stamp,seed):
    folder.mkdir(parents=True,exist_ok=True)
    note=folder/"receipt.json"
    if note.exists():
        prior=read_json(note)
        assert prior["definition"]==stamp and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==v for k,v in prior["products"].items())
        return
    torch.manual_seed(seed)
    net=SignedState().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.001)
    history=[]
    for step,idx in enumerate(order,1):
        delta,state=prediction(net,tuple(x[idx] for x in q),arm)
        if step==1:
            assert torch.equal(a[idx]+delta,a[idx])
        mse=((a[idx]+delta-target[idx])/COMMON_SCALE).square()
        optimizer.zero_grad(set_to_none=True)
        loss=mse.mean()
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        error=net.error.weight.grad.norm()
        local=net.query.weight.grad.norm()
        if step==2:
            assert local.item()>0 and (error.item()>0 if arm!="added_direct" else error.item()==0)
        optimizer.step()
        log=(loss,mse[:,:,:1].mean(),mse[:,:,:5].mean(),mse[:,:,-5:].mean(),delta.square().mean(),state.var(),grad,error,local)
        history.append([step,*torch.stack(log).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(),folder/f"step{step}.pt")
    assert np.isfinite(history).all()
    pd.DataFrame(history,columns=["step","mse","first","early5","late5","energy","state_var","gradient",
        "error_gradient","query_gradient"]).to_csv(folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(note,dict(definition=stamp,updates=len(history),parameters=sum(v.numel() for v in net.parameters()),
        products={p.name:sha_file(p) for p in folder.iterdir() if p!=note}))


def restore(folder,step):
    f=folder/f"step{step}.pt"
    assert sha_file(f)==read_json(folder/"receipt.json")["products"][f.name]
    net=SignedState().cuda().eval()
    net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return net


@torch.inference_mode()
def apply(net,q,arm,center):
    ans=[]
    for i in range(0,len(center),8):
        j=slice(i,i+8)
        delta,_=prediction(net,tuple(t[j] for t in q),arm)
        ans.append((center[j]+delta).cpu())
    return torch.cat(ans)


def run(seed):
    packs,full,identity=prep()
    old,original,novel=packs
    all_training=extended(original,novel,LOAD_FIELDS,("basis","extras"))
    field_training=extended(full[1],full[2],("c","y"),("features",))
    lookups=catalog()
    cache={"original_endpoints":error_cues(old["x"]),"original_middle":error_cues(original["x"]),
           "broader_middle":error_cues(novel["x"])}
    train_errors=torch.cat((cache["original_middle"],cache["broader_middle"]))
    base=FIT/str(seed)
    fixed=read_json(base/"receipt.json")
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    definition=dest/"definition.json"
    config=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"STATE_PROTOCOL.md"),base=sha_file(base/"receipt.json"),
                identity=identity,seed=seed,steps=list(STEPS),arms=list(CONTROLS),folds=[list(g) for g in FOLDS])
    if definition.exists():
        assert read_json(definition)==config
    else:
        write(definition,config)
    stamp=sha_file(definition)
    records,diagnosis,pinnings,anchors,cross_rows,wins=[],[],{},{},[],[]
    for fold,groups in enumerate(FOLDS):
        slots=partition(lookups,groups)
        ii,tab=indices(all_training["rows"],slots,1)
        p=pick(all_training,ii,tab,LOAD_FIELDS,("basis","extras"))
        train_data=pick(field_training,ii,tab,("y","c"),("features",))
        a,notes,groups_log=crossfit(train_data,fold,seed,dest/str(fold)/"crossfit",stamp)
        for key,value in notes.items():
            anchors[f"{fold}/crossfit/{key}"]=value
        cross_rows.extend(groups_log)
        wins.extend(dict(fold=fold,file=r.actual_file,rate=r.rate,boundary=r.boundary,
            residual_mse=float(loss)) for r,loss in zip(tab.itertuples(index=False),(p["y"]-a).square().mean((1,2,3,4)).cpu().tolist()))
        order=schedule(p,list(range(len(tab))),seed+fold)
        key=f"{fold}/broad_field_blank"
        frozen=base/key
        assert sha_file(frozen/"receipt.json")==fixed["fits"][key] and read_json(frozen/"order.json")==order
        anchor=restore_field(frozen,STEPS[-1],False)
        eval_state=[]
        for scope,ds,raw in zip(cache.keys(),packs,full):
            _,ix=fold_arrays(ds["rows"].to_dict("records"),groups)
            meta=inputs(ds,ix)
            assert set(tab.actual_file).isdisjoint(ds["rows"].iloc[ix].file)
            c=predict(anchor,raw,ix,"solve_blank").cuda()
            eval_state.append((scope,ds,ix,meta,c))
            for label,u in [(ANCHOR,c),*((k,v[ix]) for k,v in ds["refs"].items())]:
                records.extend(dict(r,scope=scope) for r in readouts(meta,u,label,0,seed,"numerical",fold))
        for arm in CONTROLS:
            folder=dest/str(fold)/arm
            u=feats(p,list(range(len(p["rows"]))),a,train_errors[ii],arm)
            train(u,arm,a,p["y"],order,folder,stamp,seed)
            pinnings[f"{fold}/{arm}"]=sha_file(folder/"receipt.json")
            for step in STEPS:
                net=restore(folder,step)
                for scope,ds,ix,meta,c in eval_state:
                    q=feats(ds,ix,c,cache[scope],arm)
                    y=apply(net,q,arm,c)
                    records.extend(dict(r,scope=scope) for r in readouts(meta,y,arm,step,seed,"numerical",fold))
                    diagnosis.extend(dict(r,scope=scope) for r in terms(meta,c.cpu(),y,arm,step,seed,fold))
            print(seed,fold,arm,"trained after the fixed direct anchor",flush=True)
    p=pd.DataFrame(records)
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert p.groupby(k).lead.nunique().eq(20).all() and not p.duplicated(k+["lead"]).any()
    p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16))
        ).to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(diagnosis).to_csv(dest/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(cross_rows).to_csv(dest/"inner_roster.csv",index=False)
    pd.DataFrame(wins).to_csv(dest/"crossfit_risk.csv",index=False)
    write(dest/"receipt.json",dict(definition=stamp,fits=pinnings,inner=anchors,updates=(len(pinnings)+len(anchors))*STEPS[-1],
        new_native_denoises=0,new_confirmation_opened=0,
        products={f.name:sha_file(f) for f in dest.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__=="__main__":
    pars=argparse.ArgumentParser(description=__doc__)
    pars.add_argument("--seed",type=int,default=42)
    run(pars.parse_args().seed)
