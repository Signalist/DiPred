"""Compare ordered Native queries at ten exactly matched physical target times."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from coverage_directions import checked_model
from fit_native_order import MODES,OUT as ORDER,ROOT,from_panels
from fit_operator import predict,restore
from native_contribution import OUT as NATIVE,view
from episode_data import Support
from physical_delay_correction import paired_panels
from probe_repeatability import PANEL_NAMES,load_panels
from regime_data import CENTER,HISTORY
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_coverage import compare
from score_external import GZIP
from score_grouped import grouped_bounds


OUT=ROOT/"common_time"
ARMS=("full_direct",*MODES,"history_query")
METRICS=("mse","dynamic","lag1","lag4","mean_field","first","early5","late5","energy","correlation")


def native_grid(y,rate):
    return torch.where(rate.view(-1,1,1,1,1)==1,y[:,:,1::2],y[:,:,:10])


def measures(estimate,target):
    error=estimate-target
    mean=error.mean(dim=2,keepdim=True)
    def scalar(x):
        return x.mean((1,2,3,4))
    e0=estimate- estimate.mean(2,keepdim=True)
    e1=target-target.mean(2,keepdim=True)
    power=scalar(e0.square())
    corr=scalar(e0*e1)/(power*scalar(e1.square())).clamp_min(1e-14).sqrt()
    return dict(mse=scalar(error.square()),dynamic=scalar((error-mean).square()),mean_field=scalar(mean.square()),
                lag1=scalar(error.diff(dim=2).square()),lag4=scalar((error[:,:,4:]-error[:,:,:-4]).square()),
                first=scalar(error[:,:,:1].square()),early5=scalar(error[:,:,:5].square()),late5=scalar(error[:,:,5:].square()),
                energy=power,correlation=corr)


def outputs(panel,rows,pred,name,seed,scope):
    q=panel["rows"].iloc[rows][["file","group","boundary","rate"]].reset_index(drop=True)
    rate=torch.as_tensor(q.rate.to_numpy(),device=panel["y"].device)
    truth=native_grid(panel["y"][rows],rate)
    guess=native_grid(pred.to(truth),rate)
    for k,v in measures(guess,truth).items():
        q[k]=v.cpu().numpy()
    q["scope"]=scope
    q["seed"]=seed
    q["arm"]=name
    q["domain"]="numerical_controlled_cylinder"
    return q


def main(seeds):
    panels,encoded,ids=load_panels()
    out=OUT/"_".join(map(str,seeds))
    out.mkdir(parents=True,exist_ok=True)
    parity=paired_panels(panels)
    parity.to_csv(out/"physical_pairs.csv",index=False)
    variant={a:tuple(from_panels(p,q,a) for p,q in zip(panels,encoded)) for a in MODES}
    helper=Support()
    variant["history_query"]=tuple(view(p,"history_query",helper) for p in panels)
    all_data=[]
    receipts={}
    for seed in seeds:
        f=ORDER/str(seed)
        n=NATIVE/str(seed)
        lock=read_json(f/"receipt.json")
        nlock=read_json(n/"receipt.json")
        receipts[str(seed)]=dict(ordered_controls=sha_file(f/"receipt.json"),strict=sha_file(n/"receipt.json"))
        for fold,held in enumerate(FOLDS):
            normal=checked_model(seed,fold,"broad")
            model={"full_direct":normal}
            for mode,folder,record in [(mode,f,lock) for mode in MODES]+[("history_query",n,nlock)]:
                key=f"{fold}/{mode}"
                loc=folder/key
                assert sha_file(loc/"receipt.json")==record["fits"][key]
                model[mode]=restore(loc,480,False)
            for i,(scope,p,q) in enumerate(zip(PANEL_NAMES,panels,encoded)):
                _,j=fold_arrays(p["rows"].to_dict("records"),held)
                for name,m in model.items():
                    current=q if name=="full_direct" else variant[name][i]
                    all_data.append(outputs(p,j,predict(m,current,j,"solve_blank"),name,seed,scope))
                for name in (CENTER,HISTORY,"native"):
                    all_data.append(outputs(p,j,p["refs"][name][j],name,seed,scope))
            print(seed,fold,"exact common physical times",flush=True)
    raw=pd.concat(all_data,ignore_index=True)
    k=["seed","scope","file","boundary","rate","arm"]
    assert not raw.duplicated(k).any()
    raw.to_csv(out/"windows.csv.gz",index=False,compression=GZIP)
    score=[]
    for scope,p in raw.groupby("scope"):
        cols=["domain","group","file","rate","arm"]
        z=p.groupby(cols,as_index=False)[list(METRICS)].mean().rename(columns={"rate":"clock","arm":"label"})
        pairs=[("full_direct",k) for k in (*MODES,"history_query",CENTER,HISTORY,"native")]
        for a,b in pairs:
            for metric in METRICS[:-1]:
                # Energy is reported as a signed difference, not as standalone skill.
                ci,n=grouped_bounds(z,metric,a,b)
                for row in compare(z,metric,a,b):
                    if row["domain"]!="macro":
                        r=row["rate"]
                        score.append(dict(row,scope=scope,arm=a,reference=b,metric=metric,groups=n,group_lo=ci[0,r],group_hi=ci[1,r]))
    paired=pd.DataFrame(score)
    paired.to_csv(out/"paired.csv",index=False)
    write(out/"receipt.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"COMMON_TIME_PROTOCOL.md"),data=ids,
                                   fits=receipts,new_native_denoises=0,new_confirmation_opened=0,exact_pairs=len(parity),
                                   products={f.name:sha_file(f) for f in out.iterdir() if f.name!="receipt.json"}))
    cols=["scope","reference","metric","effect_pct","file_lo","file_hi","group_lo","group_hi"]
    print(paired.query("rate==0 & reference in ['reversed','reflected','mean'] & metric in ['mse','dynamic','lag1','lag4']")
          [cols].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",nargs="+",type=int,default=[42,7,109])
    main(cli.parse_args().seeds)
