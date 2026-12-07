"""Evaluate short-interval consistency of the issued physical forecast, without new DiPred calls."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from boundary_forecast import crossfit, issue_data,oracle,pack,scale_fit,subset
from fit_numerical import terms
from fit_signed_state import inputs,readouts
from regime_data import CENTER,HISTORY,ROOT,concatenate
from ridge_data import FOLDS,fold_arrays
from score_components import views
from score_coverage import compare
from score_external import GZIP
from score_grouped import grouped_bounds
from score_signed_state import exact,signed

OUT=ROOT/"consistency"


def inputs_at(old,offset):
    result=dict(old)
    adjacent=torch.cat((old["x"],old["c"]),dim=2)
    result["x"]=adjacent[:,:,offset:20+offset].contiguous()
    assert result["x"].shape==old["x"].shape
    return result


def register(source,seed):
    frozen=source[-3]
    return dict(code=sha_file(__file__),protocol=sha_file(ROOT/"CONSISTENCY_PROTOCOL.md"),data=source[-1],
                short_forecaster=sha_file(frozen/"receipt.json"),seed=seed,offsets=list(range(0,20,4)),
                steps_per_probe=4,new_confirmation_opened=0)


def main(seed):
    source=issue_data(seed)
    old,new,_,_,weights,identity,_=source
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    stamp=dest/"definition.json"
    write(stamp,register(source,seed))
    oldnew=[]
    for offset in range(0,20,4):
        before=inputs_at(old,offset)
        after=inputs_at(new,offset)
        oldnew.append((pack(before),pack(after)))
    rows,diagnostic,fits=[],[],[]
    for fold,group in enumerate(FOLDS):
        i,j=fold_arrays(old["rows"].to_dict("records"),group)
        n,_=fold_arrays(new["rows"].to_dict("records"),group)
        train=concatenate(old,new,i,n)
        val=subset(old,j)
        tpre,vpre,tlearn,vlearn=[],[],[],[]
        for base,more in oldnew:
            t=tuple(torch.cat((x[i],y[n])) for x,y in zip(base,more))
            v=tuple(x[j] for x in base)
            t0,v0=crossfit(train,val,t,v,weights,identity,fold)
            tpre.append(t[0])
            vpre.append(v[0])
            tlearn.append(t0)
            vlearn.append(v0)
        a,c=(v["c"] for v in (train,val))
        y=val["y"]
        choices=[("legacy_law",torch.cat(tpre,dim=2),torch.cat(vpre,dim=2)),
                 ("learned_law",torch.cat(tlearn,dim=2),torch.cat(vlearn,dim=2)),
                 ("history_gap",train["h"],val["h"])]
        p=inputs(old,j)
        train_r=torch.as_tensor(train["rows"].rate.to_numpy(),device=c.device)
        eval_r=torch.as_tensor(val["rows"].rate.to_numpy(),device=c.device)
        for name in (CENTER,HISTORY,"native","simple_refit","ordinary_ridge","empirical"):
            rows.extend(readouts(p,old["refs"][name][j],name,0,seed,"numerical",fold))
        for name,fit,held in choices:
            s=scale_fit(a,train["y"],fit,train_r)
            fits.extend(dict(fold=fold,arm=name,rate=r+1,scale=w) for r,w in enumerate(s))
            beta=c.new_tensor(s)[eval_r-1].view(-1,1,1,1,1)
            oracle_blocks=torch.cat([oracle(q,u,v) for q,u,v in zip(c.split(4,2),y.split(4,2),held.split(4,2))],dim=2)
            candidates={name+"_raw":held,name+"_calibrated":c+beta*(held-c),
                        name+"_window_oracle":oracle(c,y,held),name+"_block_oracle":oracle_blocks}
            for label,result in candidates.items():
                rows.extend(readouts(p,result,label,1,seed,"numerical",fold))
                diagnostic.extend(terms(p,c.cpu(),result.cpu(),label,1,seed,fold))
        print(fold,"short consistency scored",flush=True)
    p,d=pd.DataFrame(rows),pd.DataFrame(diagnostic)
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    assert p.groupby(["file","boundary","rate","arm"]).lead.nunique().eq(20).all()
    p.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    d.to_csv(dest/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(fits).to_csv(dest/"coefficients.csv",index=False)
    signed(d).to_csv(dest/"signed_summary.csv",index=False)
    numbers=[]
    for view,table,metrics in views(p):
        gr=table.assign(clock=table.rate,label=table.arm).groupby(["domain","group","file","clock","label"],as_index=False
                                                               )[list(metrics)].mean()
        for a in d.arm.unique():
            references=(CENTER,"legacy_law_calibrated") if a=="learned_law_calibrated" else (CENTER,)
            for b in references:
                for m in metrics:
                    ci,n=grouped_bounds(gr,m,a,b)
                    for r in compare(gr,m,a,b):
                        if r["domain"]!="macro":
                            k=r["rate"]
                            numbers.append(dict(view=view,arm=a,reference=b,metric=m,groups=n,
                                group_lo=ci[0,k],group_hi=ci[1,k],**r))
    table=pd.DataFrame(numbers)
    table.to_csv(dest/"paired.csv",index=False)
    write(dest/"receipt.json",dict(definition=sha_file(stamp),decomposition=exact(p,d),updates=0,new_native_denoises=0,
        new_confirmation_opened=0,products={f.name:sha_file(f) for f in dest.iterdir() if f.name!="receipt.json"}))
    print(table.query("view=='full' & metric=='mse'").loc[:,[
          "arm","reference","rate","effect_pct","file_lo","file_hi","candidate_mse","reference_mse"]].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,default=42)
    main(cli.parse_args().seed)
