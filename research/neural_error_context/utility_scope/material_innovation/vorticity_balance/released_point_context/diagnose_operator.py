"""Measure correction direction and energy on the exact source and held-out physical fields."""
import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from fit_operator import DIFFERENCE, OUT as FIT, ROOT, STEPS, datasets, predict, restore, subset
from ridge_data import FOLDS, fold_arrays
from train_prefix import configure

OUT = ROOT/"direction"


def components(error,delta):
    reduce = (1,2,3,4)
    c = error.square().mean(reduce)
    ed = (error*delta).mean(reduce)
    d2 = delta.square().mean(reduce)
    alpha = torch.where(d2>0,ed/d2,torch.zeros_like(d2)).clamp(0,2)
    final = (error-delta).square().mean(reduce)
    optim = (error-alpha.view(-1,1,1,1,1)*delta).square().mean(reduce)
    assert torch.allclose(final,c-2*ed+d2,atol=3e-8,rtol=2e-6)
    return torch.stack((c,2*ed,d2,final,optim,alpha),dim=1).numpy()


def run():
    configure()
    old,new,_ = datasets()
    records=[]
    proof={}
    for mode,root in (("free",FIT),("state_difference",DIFFERENCE)):
        frozen = root/"42"
        proof[mode]=sha_file(frozen/"receipt.json")
        for fold,groups in enumerate(FOLDS):
            i,j = fold_arrays(old["rows"].to_dict("records"),groups)
            n,_ = fold_arrays(new["rows"].to_dict("records"),groups)
            train = subset(old,new,i,n)
            for step in STEPS:
                net = restore(frozen/str(fold)/"solve_aligned",step,mode=="state_difference")
                windows = (("source",train,list(range(len(train["rows"])))),("held",old,j))
                for sample,panel,index in windows:
                    prediction = predict(net,panel,index,"solve_aligned")
                    center,truth = (panel[key][index].cpu() for key in ("c","y"))
                    names = panel["rows"].iloc[index][["file","group","rate","boundary"]].reset_index(drop=True)
                    data = components(truth-center,prediction-center)
                    fields = ["anchor_mse","twice_dot","energy","mse","oracle_mse","oracle_scale"]
                    scored = pd.concat((names,pd.DataFrame(data,columns=fields)),axis=1)
                    records.append(scored.assign(scope=sample,fold=fold,checkpoint=step,mode=mode))
    out = pd.concat(records,ignore_index=True)
    OUT.mkdir(exist_ok=True,parents=True)
    out.to_csv(OUT/"windows.csv",index=False)
    keys = ["mode","scope","checkpoint","rate"]
    avg = out.groupby([*keys,"file"],as_index=False)[fields].mean().groupby(keys,as_index=False)[fields].mean()
    avg["relative_gain_pct"] = 100*(1-avg.mse/avg.anchor_mse)
    avg["oracle_gain_pct"] = 100*(1-avg.oracle_mse/avg.anchor_mse)
    avg["cosine_of_average_terms"] = avg.twice_dot/(2*np.sqrt(avg.anchor_mse*avg.energy))
    avg.to_csv(OUT/"summary.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fit=proof,updates=0,new_native_denoises=0,
        new_confirmation_opened=0,labels_only_offline=True,
        products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))
    print(avg.round(7).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
