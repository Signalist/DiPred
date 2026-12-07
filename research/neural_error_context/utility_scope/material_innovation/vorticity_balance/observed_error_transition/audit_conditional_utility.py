"""Measure single-issue predictability of a physically matched relative forecast risk."""
import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from coverage_data import Banks
from episode_data import Support
from fit_observed_transition import ROOT
from fit_cold_geometry import GEOMETRIES
from prepare_coverage import ROOT as SOURCE
from train_prefix import configure
from transition_model import encode_history

OUT=ROOT/"conditional_utility"
TARGET="numerical_cylinder"
ARMS=("single","paired","shuffled_pair")
SEEDS=(42,7,109)


def rms(x):
    return x.square().mean((1,2,3,4)).sqrt()


def flat(x):
    return x.reshape(len(x),-1)


def cosine(a,b):
    a,b=flat(a),flat(b)
    return (a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-12)


@torch.inference_mode()
def pack(data,helper):
    meta,fields,forecast=data
    keys=meta[meta.domain.isin(GEOMETRIES)].copy().sort_values(["domain","file","boundary","rate"])
    start=keys.index.to_list()
    assert keys.groupby(["domain","file","boundary"]).rate.nunique().eq(2).all()
    fast=start[::2]
    slow=start[1::2]
    assert torch.equal(fields["x"][fast,:,1::2],fields["x"][slow,:,-10:])
    assert torch.equal(fields["y"][fast,:,1::2],fields["y"][slow,:,:10])
    parts=[]
    errors=[]
    for i in range(0,len(keys),8):
        indices=start[i:i+8]
        rate=torch.tensor(keys.iloc[i:i+8].rate.to_list(),device="cuda")
        x,y=[fields[k][indices].cuda() for k in ("x","y")]
        p,h,b=[forecast[k][indices].cuda() for k in ("prior_final","fixed_H","native")]
        take=torch.where(rate[:,None].eq(1),torch.arange(1,20,2,device="cuda"),torch.arange(10,device="cuda"))
        collect=lambda f:f.gather(2,take[:,None,:,None,None].expand(-1,2,-1,32,64))
        pv,hv,bv,yv=map(collect,(p,h,b,y))
        last=x[:,:,-1:]
        observed=torch.where(rate[:,None,None,None,None].eq(1),x[:,:,1::2],x[:,:,-10:])
        motion=observed.diff(dim=2)
        gap=pv-hv
        magnitude=[rms(z) for z in (x-last,motion,x[:,:,4:]-x[:,:,:-4],pv-last,hv-last,bv-last,gap,bv-hv,bv-pv,
                                    pv.diff(dim=2),hv.diff(dim=2),gap.diff(dim=2))]
        angle=[cosine(a,b) for a,b in ((pv-last,hv-last),(bv-hv,gap),(pv.diff(dim=2),hv.diff(dim=2)),
                                     (gap.diff(dim=2),motion))]
        hraw,packets=encode_history(x,rate,helper)
        signature=packets["signed"][:,8:12]
        statistics=[signature.mean((2,3,4)),signature.square().mean((2,3,4)).sqrt(),hraw.square().mean((1,2,3))[:,None].sqrt()]
        parts.append(torch.cat((torch.stack(magnitude,1).clamp_min(1e-10).log(),torch.stack(angle,1),rate[:,None],*statistics),1).cpu())
        errors.append(torch.stack((rms(pv-yv).square(),rms(hv-yv).square(),rms(p-y).square(),rms(h-y).square()),1).cpu())
    q=torch.cat(parts)
    e=torch.cat(errors)
    assert q.isfinite().all() and e.isfinite().all()
    result=keys.reset_index(drop=True)
    return result,q,e


def response(risk):
    return (risk[:,1]-risk[:,0])/(risk[:,1]+risk[:,0]).clamp_min(1e-16)


def fit(x,obs,table,y,seed):
    mapping={k:i for i,k in enumerate(zip(table.domain,table.file,table.boundary,table.rate))}
    slow_ix=[]
    fast_ix=[]
    wrong=[]
    for (domain,file),group in table.groupby(["domain","file"]):
        positions=sorted(group.boundary.unique().tolist())
        assert len(positions)>=2
        for j,k in enumerate(positions):
            fast_ix.append(mapping[domain,file,k,1])
            slow_ix.append(mapping[domain,file,k,2])
            wrong.append(mapping[domain,file,positions[j-1],2])
    fast,slow,swap=map(torch.tensor,(fast_ix,slow_ix,wrong))
    assert sorted(slow.tolist())==sorted(swap.tolist()) and not torch.any(slow==swap)
    mu=x.mean(0)
    sigma=x.std(0).clamp_min(1e-6)
    x=(x-mu)/sigma
    obs=(obs-mu)/sigma
    out={}
    for arm in ARMS:
        torch.manual_seed(seed)
        m=nn.Sequential(nn.Linear(x.shape[1],24),nn.SiLU(),nn.Linear(24,1),nn.Tanh())
        opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.001)
        to=swap if arm=="shuffled_pair" else slow
        for _ in range(320):
            pred=m(x).flatten()
            loss=(pred-y).square().mean()
            if arm!="single":
                loss=loss+.5*((pred[fast]-pred[to])-(y[fast]-y[to])).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            out[arm]=m(obs).flatten().numpy()
    return out


def paired(records):
    result=[]
    for (domain,seed,arm),g in records.groupby(["domain","seed","arm"]):
        c=g.set_index(["file","boundary","rate"])[["target","predicted","selected_full_risk","p_full","h_full","selected_common_risk","p_common","h_common"]].sort_index()
        q=c.unstack("rate")
        x,y=(q[k][1]-q[k][2] for k in ("target","predicted"))
        err=q.assign(pair_square=(x-y).pow(2),delta_sign=(x*y).gt(0).astype(float),
                     opposite_true=(q.target[1]*q.target[2]).lt(0).astype(float)).groupby(level="file").mean()
        full=g.groupby("file")[["selected_full_risk","p_full","h_full","selected_common_risk","p_common","h_common"]].mean()
        z=full.to_numpy()
        cycles=np.random.default_rng(721).integers(0,len(z),size=(2400,len(z)))
        average=z[cycles].mean(1)
        out=full.mean()
        pct=100*(1-average[:,0]/average[:,2])
        result.append(dict(domain=domain,seed=seed,arm=arm,files=len(full),pair_rmse=float(np.sqrt(err.pair_square.mean())),
                           pair_sign=float(err.delta_sign.mean()),actual_pair_switch=float(err.opposite_true.mean()),
                           vs_history_full_pct=100*(1-out.selected_full_risk/out.h_full),
                           vs_prior_full_pct=100*(1-out.selected_full_risk/out.p_full),
                           vs_history_common_pct=100*(1-out.selected_common_risk/out.h_common),
                           file_lo=np.quantile(pct,.025),file_hi=np.quantile(pct,.975)))
    return pd.DataFrame(result)


def comparison(raw):
    chosen=raw[raw.arm.isin(ARMS)]
    table=chosen.set_index(["domain","file","boundary","seed","arm","rate"])[["target","predicted"]].unstack("rate")
    contrast=(table["predicted"][1]-table["predicted"][2])-(table["target"][1]-table["target"][2])
    by_file=contrast.pow(2).groupby(level=["domain","file","arm"]).mean().unstack("arm")
    rows=[]
    for domain,g in by_file.groupby(level="domain"):
        for reference in ("single","shuffled_pair"):
            p=g[["paired",reference]].to_numpy()
            draws=np.random.default_rng(523).integers(0,len(p),size=(2400,len(p)))
            b=p[draws].mean(1)
            effect=100*(1-(b[:,0]/b[:,1])**.5)
            rows.append(dict(domain=domain,reference=reference,pair_rmse_reduction_pct=100*(1-(p[:,0].mean()/p[:,1].mean())**.5),
                             file_lo=np.quantile(effect,.025),file_hi=np.quantile(effect,.975)))
    return pd.DataFrame(rows)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    helper=Support()
    d=Banks()
    m,x,e=pack(d.panels["train"],helper)
    q,v,g=pack(d.panels["held"],helper)
    keep=m.domain.ne(TARGET).to_numpy()
    train=m[keep].reset_index(drop=True)
    fit_target=response(e[keep])
    target=response(g).numpy()
    results=[]
    for seed in SEEDS:
        heads=fit(x[keep],v,train,fit_target,seed)
        heads.update(always_P=np.ones(len(q)),always_H=-np.ones(len(q)),oracle_20=np.where(g[:,2]<g[:,3],1.,-1.))
        for arm,p in heads.items():
            select=p>0
            r=q[["domain","file","origin","boundary","rate"]].assign(seed=seed,arm=arm,target=target,predicted=p,
                p_common=g[:,0],h_common=g[:,1],p_full=g[:,2],h_full=g[:,3],
                selected_full_risk=np.where(select,g[:,2],g[:,3]),selected_common_risk=np.where(select,g[:,0],g[:,1]))
            results.append(r)
    p=pd.concat(results,ignore_index=True)
    assert not p.duplicated(["domain","file","boundary","rate","seed","arm"]).any()
    p.to_csv(OUT/"windows.csv",index=False)
    s=paired(p)
    s.loc[s.arm.eq("oracle_20"),["pair_rmse","pair_sign"]]=np.nan
    comparison(p).to_csv(OUT/"paired_contrasts.csv",index=False)
    s.to_csv(OUT/"scores.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"CONDITIONAL_UTILITY.md"),
          training_source=sha_file(SOURCE/"coverage_source.json"),train_rows=len(m[keep]),held_rows=len(q),
          cold_geometry=TARGET,updates=3*3*320,new_native_denoises=0,
          products={p.name:sha_file(p) for p in OUT.glob("*.csv")}))
    print(s.groupby(["domain","arm"])[["pair_rmse","pair_sign","actual_pair_switch","vs_history_full_pct","vs_prior_full_pct"]]
          .mean().to_string(),flush=True)


if __name__=="__main__":
    main()
