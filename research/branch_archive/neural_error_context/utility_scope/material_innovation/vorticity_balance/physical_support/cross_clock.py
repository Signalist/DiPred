"""Trace the same-physical-time corrections and fixed-weight clock interventions."""
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from clock_model import ClockReadout
from fit_clock_support import LOCK,OUT as FIT,ROOT,SEED,STEPS,predict
from physical_data import load
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from train_prefix import configure

OUT=ROOT/"cross"
ARMS=("physical","frame","mistimed","motion")


def demean(v):
    return v-v.mean(2,keepdim=True)


def average(a):
    return a.mean((1,2,3,4))


def compare_fields(y,base,own,alt):
    residual=demean(y-base).double()
    d=demean(own).double()
    other=demean(alt).double()
    power=average(d.square())
    alternate=average(other.square())
    ratio=(power/alternate.clamp_min(1e-24)).sqrt().view(-1,1,1,1,1)
    swapped=other*ratio
    cosine=average(d*other)/(power*alternate).clamp_min(1e-24).sqrt()
    return torch.stack((average(residual.square()),average((residual-d).square()),
                        average((residual-swapped).square()),cosine,power,alternate),dim=1).cpu().tolist()


@torch.no_grad()
def fixed_clock(source,control,folder,base,y):
    p=folder/f"step{STEPS[-1]}.pt"
    reg=read_json(folder/"receipt.json")
    assert reg["lock"]==sha_file(LOCK) and reg["products"][p.name]==sha_file(p)
    model=ClockReadout().cuda().eval()
    model.load_state_dict(torch.load(p,map_location="cuda",weights_only=True))
    p0,_,truth_weights=model(*source)
    p1,_,wrong_weights=model(*control)
    error=demean((y-base).double())
    def deviation(q):
        return average((error-q.double()).square())
    change=(truth_weights-wrong_weights).abs().sum(2).mean((1,2,3))
    energy=average((p0-p1).double().square())
    results=torch.stack((deviation(p0),deviation(p1),change,energy),dim=1).cpu().tolist()
    return results


@torch.no_grad()
def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    panels,_,checks=load()
    run=FIT/"screen"
    rows=[]
    clock=[]
    for fold,g in enumerate(FOLDS):
        for domain,b in panels.items():
            _,keep=fold_arrays(b.rows,g)
            a,z=zip(*[(i,j) for i,j in b.pairs if i in keep])
            s=list(a)+list(z)
            y_a,y_z=b.y[list(a)][:,:,1::2],b.y[list(z)][:,:,:10]
            assert torch.equal(y_a,y_z)
            for arm in ARMS:
                x=tuple(v[s] for v in b.inputs[arm])
                folder=run/f"{fold}_{SEED}_{arm}"
                d=predict(x,folder,STEPS[-1]).cuda()
                own=d[:len(a),:,1::2]
                slow=d[len(a):,:,:10]
                resident=compare_fields(y_a,b.base[list(a)][:,:,1::2],own,slow)
                foreign=compare_fields(y_z,b.base[list(z)][:,:,:10],slow,own)
                for rate,ids,values in ((1,a,resident),(2,z,foreign)):
                    for j,v in zip(ids,values):
                        meta={k:b.rows[j][k] for k in ("file","group","origin","boundary")}
                        named=("base","local","swapped","cosine","local_energy","other_energy")
                        rows.append(dict(domain=domain,arm=arm,rate=rate,**meta,**dict(zip(named,v))))
                if arm=="physical":
                    ctrl=tuple(v[s] for v in b.inputs["mistimed"])
                    response=fixed_clock(x,ctrl,folder,b.base[s],b.y[s])
                    for j,v in zip(s,response):
                        meta={k:b.rows[j][k] for k in ("file","group","origin","boundary","rate")}
                        clock.append(dict(domain=domain,**meta,**dict(zip(("original","wrong","attention_l1","difference_energy"),v))))
    result=pd.DataFrame(rows)
    assert len(result)==128*len(ARMS)
    result.to_csv(OUT/"swapped_windows.csv",index=False)
    paired=[]
    for (dom,rate,arm),q in pd.concat((result,result.assign(rate=0))).groupby(["domain","rate","arm"]):
        fields=q.groupby(["group","file"])[["local","swapped","base","cosine","local_energy","other_energy"]].mean()
        for act,ref in (("local","base"),("swapped","base"),("local","swapped")):
            paired.append(dict(domain=dom,rate=rate,arm=arm,intervened=act,reference=ref,cosine=fields.cosine.mean(),
                               **boot(fields[[act,ref]],gain)))
    table=pd.DataFrame(paired)
    table.to_csv(OUT/"swapped_paired.csv",index=False)
    raw_clock=pd.DataFrame(clock)
    assert len(raw_clock)==128
    raw_clock.to_csv(OUT/"fixed_weight_windows.csv",index=False)
    assess=[]
    for (dom,rate),p in pd.concat((raw_clock,raw_clock.assign(rate=0))).groupby(["domain","rate"]):
        cases=p.groupby(["group","file"])[["original","wrong","attention_l1","difference_energy"]].mean()
        assess.append(dict(domain=dom,rate=rate,attention_l1=cases.attention_l1.mean(),energy=cases.difference_energy.mean(),
                           **boot(cases[["original","wrong"]],gain)))
    score=pd.DataFrame(assess)
    score.to_csv(OUT/"fixed_weight_paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fits=sha_file(run/"receipt.json"),
          verified_support=checks,swap_windows=len(result),same_weight_windows=len(raw_clock),new_denoises=0,
          products={k.name:sha_file(k) for k in OUT.glob("*.csv")}))
    print(score.to_string(index=False),flush=True)
    print(table.query('rate==0 and reference=="swapped"')
          [["domain","arm","cosine","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
