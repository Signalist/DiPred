"""Predict future projected signs from direct spatial-temporal support/direction correspondences."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from episode_data import Support
from fit_regime_probe import STEPS,evaluate,restore,train
from fit_signed_state import inputs as scoring_inputs,readouts,schedule
from frame_context import support_raw
from regime_data import ROOT,concatenate,cue_pack,datasets,moments
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_external import GZIP

OUT=ROOT/"relation"
ARMS=("direct_signed","direct_abs","shifted_support","relation_off")


def repeat_blocks(x,n):
    return x.repeat(1,1,n,1,1)


def centered(x):
    n,c,t,y,w=x.shape
    parts=x.reshape(n,c,t//4,4,y,w)
    return (parts-parts.mean(dim=3,keepdim=True)).reshape_as(x)


def corr(a,b):
    energy=moments(a,a)*moments(b,b)
    return (moments(a,b)/energy.clamp_min(1e-10).sqrt()).clamp(-1,1)


@torch.no_grad()
def relation(p):
    helper=Support()
    inputs=[support_raw(x,helper) for x in p["x"].split(8)]
    errors=[torch.cat([part[i][2] for part in inputs]) for i in range(3)]
    base=p["basis"]
    dynamic=tuple(centered(v) for v in base)
    result=[]
    for shift in (0,2):
        lanes=[]
        for e in errors:
            moved=e.roll(shift,dims=2)
            torch.testing.assert_close(e.mean(2),moved.mean(2),atol=5e-8,rtol=2e-6)
            torch.testing.assert_close(e.square().mean(2),moved.square().mean(2),atol=5e-8,rtol=2e-6)
            for axis,d in zip(base,dynamic):
                future=repeat_blocks(moved,axis.shape[2]//4)
                lanes.extend((corr(future,axis),corr(centered(future),d)))
        result.append(torch.cat(lanes,dim=1))
    assert all(z.isfinite().all() for z in result)
    return tuple(result)


def cues(common, observed, arm):
    a,b=observed
    if arm=="direct_abs":
        extra=a.abs()
    elif arm=="shifted_support":
        extra=b
    elif arm=="relation_off":
        extra=torch.zeros_like(a)
    else:
        extra=a
    return torch.cat((common,extra),dim=1)


def run(seed):
    old,new,identity=datasets()
    ro,rn=map(relation,(old,new))
    out=OUT/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    definition=out/"definition.json"
    spec=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"RELATION_PROTOCOL.md"),identity=identity,
        learner=sha_file(ROOT/"fit_regime_probe.py"),arms=list(ARMS),steps=list(STEPS),
        seed=seed,folds=[list(g) for g in FOLDS])
    if definition.exists():
        assert read_json(definition)==spec
    else:
        write(definition,spec)
    stamp=sha_file(definition)
    rows,diag,orient,models=[],[],[],{}
    for fold,groups in enumerate(FOLDS):
        i,j=fold_arrays(old["rows"].to_dict("records"),groups)
        n,_=fold_arrays(new["rows"].to_dict("records"),groups)
        sample=concatenate(old,new,i,n)
        assert set(sample["rows"].file).isdisjoint(old["rows"].iloc[j].file)
        order=schedule(sample,list(range(len(sample["rows"]))),seed+fold)
        ds=tuple(torch.cat((a[i],b[n])) for a,b in zip(ro,rn))
        ev=tuple(x[j] for x in ro)
        train_base=cue_pack(sample["fixed"],sample["extras"],"signed")
        eval_base=cue_pack(old["fixed"][j],tuple(v[j] for v in old["extras"]),"signed")
        phase=scoring_inputs(old,j)
        for label,v in old["refs"].items():
            rows.extend(readouts(phase,v[j],label,0,seed,"numerical",fold))
        for arm in ARMS:
            folder=out/str(fold)/arm
            x=cues(train_base,ds,arm)
            q=cues(eval_base,ev,arm)
            train(x,sample["truth"],sample["active"],folder,order,seed,stamp)
            models[str(folder.relative_to(out))]=sha_file(folder/"receipt.json")
            with torch.inference_mode():
                for s in STEPS:
                    field=restore(folder,q.shape[1],s)(q)*old["active"][j]
                    p,e,t=evaluate(phase,old,j,field,arm,s,seed,fold)
                    rows.extend(p)
                    diag.extend(e)
                    orient.append(t)
            print(seed,fold,arm,"fit and scored",flush=True)
    p=pd.DataFrame(rows)
    k=["file","boundary","rate","arm","checkpoint"]
    assert not p.duplicated(k+["lead"]).any() and p.groupby(k).lead.nunique().eq(20).all()
    p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16))
        ).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(diag).to_csv(out/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(orient,ignore_index=True).to_csv(out/"signed_tiles.csv.gz",index=False,compression=GZIP)
    write(out/"receipt.json",dict(definition=stamp,fits=models,updates=len(models)*STEPS[-1],new_native_denoises=0,
        new_confirmation_opened=0,products={p.name:sha_file(p) for p in out.iterdir() if p.is_file() and p.name!="receipt.json"}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    run(p.parse_args().seed)
