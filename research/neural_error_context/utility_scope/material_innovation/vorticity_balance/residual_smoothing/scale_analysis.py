"""Identify learned increment alignment, amplitude, and original-file generalization."""
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from fit_smoother import OUT as FIT,ROOT,STEPS,load,predict
from issue_centres import observed
from ridge_data import FOLDS,fold_arrays
from sampling_context.score_context import boot,gain
from strong_numeric import OUT as REBASED,rebase
from train_prefix import configure

OUT=ROOT/"scale"


@torch.no_grad()
def stats(pred,base,y):
    e=y.double()-base.double()
    d=pred.double()-base.double()
    e=e-e.mean(2,keepdim=True)
    d=d-d.mean(2,keepdim=True)
    mean=lambda a:a.mean((1,2,3,4))
    dot=mean(d*e)
    power=mean(d.square())
    alpha=(dot/power.clamp_min(1e-20)).clamp(0,1)
    return torch.stack((mean(e.square()),mean((e-d).square()),2*dot,power,
                         mean((e-d*alpha[:,None,None,None,None]).square()),alpha),dim=1).cpu().tolist()


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    panels,_=load()
    history={k:observed(k)[0]["x"] for k in panels}
    rates={}
    for key,x in history.items():
        r=torch.tensor([q["rate"] for q in panels[key].rows],dtype=x.dtype)
        rates[key]=x[:,:,-5:].diff(dim=2).square().mean((1,2,3,4)).sqrt()/r
    baseline={scope:FIT/scope for scope in ("mixed","measured")}
    baseline["strong_numeric"]=REBASED
    raw=[]
    models={}
    for scope,path in baseline.items():
        if scope=="strong_numeric":
            panels["numerical"]=rebase(panels["numerical"])
        models[scope]=sha_file(path/"receipt.json")
        for domain,b in panels.items():
            for fold,g in enumerate(FOLDS):
                for split,ids in zip(("fit","held"),fold_arrays(b.rows,g)):
                    if split=="fit" and domain=="numerical" and scope=="measured":
                        split="untrained_source"
                    folder=path/f"{fold}_42_bidirectional"
                    for start in range(0,len(ids),4):
                        sel=ids[start:start+4]
                        base=b.base[sel]
                        p=predict(b.inp[0][sel],b.inp[2][sel],base,folder,"bidirectional",STEPS[-1])
                        for i,res in zip(sel,stats(p,base.cpu(),b.target[sel].cpu())):
                            attrs={k:b.rows[i][k] for k in ("file","group","origin","rate")}
                            raw.append(dict(scope=scope,domain=domain,fold=fold,split=split,**attrs,
                                            activity=float(rates[domain][i]),
                                            **dict(zip(("base","actual","alignment","energy","oracle_amplitude","oracle_coefficient"),res))))
    df=pd.DataFrame(raw)
    df.to_csv(OUT/"windows.csv",index=False)
    pairs=[]
    for (scope,domain,split),p in df.groupby(["scope","domain","split"]):
        files=p.groupby(["group","file"])[["actual","base","alignment","energy","oracle_amplitude"]].mean()
        assert len(files)==16
        for candidate in ("actual","oracle_amplitude"):
            pairs.append(dict(scope=scope,domain=domain,split=split,arm=candidate,align=files.alignment.mean(),
                              energy=files.energy.mean(),**boot(files[[candidate,"base"]],gain)))
    table=pd.DataFrame(pairs)
    table.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),training= models,rows=len(raw),new_denoises=0,
           true_future_proxy_amplitude=True,products={k.name:sha_file(k) for k in OUT.glob("*.csv")}))
    print(table.query('domain=="measured"')
          [["scope","split","arm","effect_pct","file_lo","file_hi","align","energy"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
