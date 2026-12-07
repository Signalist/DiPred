"""Measure whether a frozen motion state predicts errors left by a stronger anchor."""
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from cf_archive import canonical
from fit_confidence import clock_apply
from fit_cylinder_state import features
from freeze_states import BASE,CALIBRATED,RAW,ROOT,RECEIPT,read
from history_basis import native_defaults
from issue_centres import observed
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from run_transfer import CALIBRATION
from sampling_context.score_context import boot,gain
from score_external import GZIP
from score_frozen import valid
from spectral_phase_data import load as panels
from state_interventions import capture,feed_once,readout
from train_prefix import configure

OUT=ROOT/"recenter"
SEEDS=(42,7,109)


def settle(a):
    return a-a.mean(2,keepdim=True)


def gain_values(x,y):
    return (x*y).mean((1,3,4)),x.square().mean((1,3,4))


def fit_scale(dot,energy,table,ids):
    f=table.iloc[ids].assign(dot=dot[ids].mean(1).tolist(),energy=energy[ids].mean(1).tolist())
    v=f.groupby(["rate","file"])[["dot","energy"]].mean().groupby(level=0).mean()
    return (v["dot"]/v["energy"].clip(lower=1e-12)).clip(lower=0).to_dict()


def summarize(q):
    records=[]
    for (domain,rate),a in pd.concat((q,q.assign(rate=0))).groupby(["domain","rate"]):
        for seed,v in ((0,a),*a.groupby("seed")):
            for arm,r in v.groupby("arm"):
                t=r.groupby(["group","file"])[["base_mse","unit_mse","source_mse","oracle_mse"]].mean()
                assert len(t)==16
                for mode in ("unit_mse","source_mse","oracle_mse"):
                    records.append(dict(domain=domain,rate=rate,seed=seed,arm=arm,mode=mode,**boot(t[[mode,"base_mse"]],gain)))
    out=pd.DataFrame(records)
    out.to_csv(OUT/"paired.csv",index=False)
    print(out.query("seed==0 and rate==0")[["domain","arm","mode","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


@torch.no_grad()
def run():
    configure()
    native_defaults()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    history,targets=panels()
    a=[]
    definition=read_json(CALIBRATION)["candidates"]
    for domain,p in history.items():
        f=read(domain)
        valid(p,f)
        source,_=observed(domain)
        bank={k:v.cuda() for k,v in f["bank"].items()}
        table=pd.DataFrame(f["rows"])
        y=p.target
        for seed in SEEDS:
            net,_=canonical("support",seed)
            old=f["forecasts"][str(seed)]
            clock={int(k):v for k,v in definition[str(seed)]["fit_clock"].items()}
            zero=[]
            ha,cur=features(bank,table,RAW)
            for j in range(0,len(ha),4):
                k=slice(j,j+4)
                f0=capture(net,ha[k],cur[k])
                reset=feed_once(net,f0.initial[:,:,None].expand_as(f0.previous),f0.query)
                output=readout(net,reset,f0.local,f0.observed)
                zero.append(clock_apply(clock,table.iloc[k],bank[BASE][k],output)[0])
            reset=torch.cat(zero)
            sent=old[CALIBRATED].cuda()
            current=sent-bank[BASE]
            recurrence=sent-reset
            direct=old["motion_parallel"].cuda()-bank[BASE]
            proxy=source["pred"][str(seed)]["full"].cuda() if domain=="numerical" else p.base
            error=y-proxy
            error2=error.square().mean((1,3,4))
            dirs=dict(motion=settle(current),independent_memory=settle(recurrence),parallel=settle(direct),
                      misplaced_memory=settle(recurrence).roll(5,dims=2))
            for arm,u in dirs.items():
                dot,energy=gain_values(u,error)
                if arm=="misplaced_memory":
                    e0=gain_values(dirs["independent_memory"],error)[1]
                    u=u*(e0/energy.clamp_min(1e-12)).sqrt()[:,None,:,None,None]
                    u=settle(u)
                    dot,energy=gain_values(u,error)
                for fold,group in enumerate(FOLDS):
                    fit,held=fold_arrays(f["rows"],group)
                    factors=fit_scale(dot,energy,table,fit)
                    for j in held:
                        r=table.iloc[j]
                        v=dot[j]
                        q=energy[j]
                        k=factors[r.rate]
                        oracle=(v.sum()/q.sum().clamp_min(1e-12)).clamp_min(0)
                        e=error2[j]
                        values=(e,e-2*v+q,e-2*k*v+k*k*q,e-2*oracle*v+oracle.square()*q,v,q)
                        meta=dict(domain=domain,seed=seed,fold=fold,arm=arm,file=r.file,group=r.group,rate=r.rate,
                                  origin=r.origin,boundary=r.boundary,trained_scale=k)
                        for i,row in enumerate(zip(*(z.tolist() for z in values)),1):
                            keys=("base_mse","unit_mse","source_mse","oracle_mse","dot","energy")
                            a.append(dict(meta,lead=i,**dict(zip(keys,row))))
        print(domain,"strong-point residual directions scored",flush=True)
    data=pd.DataFrame(a)
    assert data.groupby(["domain","file","origin","rate","seed","arm"]).lead.nunique().eq(20).all()
    data.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    summarize(data)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),issue=sha_file(RECEIPT),protocol=sha_file(ROOT/"RECENTER.md"),
          targets=targets,rows=len(data),new_native_denoises=0,
          products={x.name:sha_file(x) for x in OUT.iterdir() if x.name!="receipt.json"}))


if __name__=="__main__":
    run()
