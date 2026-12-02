"""Distinguish a conditional DiPred response from a shared temporal filter on true past error."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from .data import Episodes,ROOT,groups
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_native_tangent import linearized,wave
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure

LOCAL=80
PATCH=slice(LOCAL,LOCAL+360)
SELF=slice(PATCH.stop,PATCH.stop+40)
OTHER=slice(SELF.stop,SELF.stop+40)
TARGET=OTHER.stop
MODES={"current":[], "time_filter":list(range(PATCH.start+4,PATCH.stop,9)),
       "space_time_filter":list(range(PATCH.start,PATCH.stop)),
       "native":list(range(SELF.start,SELF.stop)),"other_history":list(range(OTHER.start,OTHER.stop)),
       "space_time_native":list(range(PATCH.start,SELF.stop)),
       "space_time_other":list(range(PATCH.start,PATCH.stop))+list(range(OTHER.start,OTHER.stop))}


@torch.inference_mode()
def gather(model,draw,ds,role,seed):
    sampler=SingleDiffusion(draw.native)
    rows,matrices=[],[]
    case_groups=groups(ds.cases(200,role,seed),4 if role=="fit" else 2)
    for batch in case_groups:
        assert len({r["file"] for r in batch})==1
        seq=ds.load(batch,100)
        x=seq[:,:,:20].contiguous()
        data=[]
        last=x
        def issued(t,h,p):
            nonlocal last
            assert torch.equal(last,h)
            last=p
            data.append((t,h,draw.field,p))
        labels=[]
        def count(_,args):
            labels.append(int(args[1][0]))
        hook=draw.native.net.net.register_forward_pre_hook(count)
        try:
            if role=="fit":
                predict_without_source_donors(model,x,5,batch,issued)
            else:
                model(x,100,observe=issued)
            assert labels==[99,66,33,0]*5
            labels.clear()
            for t,h,b,p in (data[1],data[4]):
                # Fix the perturbation and waveform. Change only the point at which
                # the native input derivative is evaluated to another same-file origin.
                past=wave(seq[:,:,t:t+20]-h)
                other=h.roll(1,0)
                primal,a=linearized(sampler.draw,h,past)
                other_b,m=linearized(sampler.draw,other,past)
                assert (primal-b).abs().max()<5e-6 and (other_b-b.roll(1,0)).abs().max()<5e-6
                e=seq[:,:,t+20:t+40]-p
                fields=[v.flatten(1,2).flatten(2) for v in (wave(p),wave(b))]
                fields.extend([F.unfold(past.flatten(1,2),3,padding=1),wave(a).flatten(1,2).flatten(2),
                               wave(m).flatten(1,2).flatten(2),wave(e).flatten(1,2).flatten(2)])
                z=torch.cat(fields,1).double()
                # Float32 storage only; moments are accumulated on double-precision fields.
                matrices.append((z@z.transpose(1,2)/z.size(2)).float().cpu().numpy())
                for i,r in enumerate(batch):
                    rows.append(dict(role=role,seed=seed,t=t,file=r["file"],condition=r["re"],origin=r["start"],
                                     other_origin=batch[(i-1)%len(batch)]["start"],mse=float(e[i].square().mean())))
            assert labels==[99,66,33,0]*4
        finally:
            hook.remove()
    return pd.DataFrame(rows),np.concatenate(matrices)


def evaluate(rows,m):
    regimes=sorted(rows[rows.role=="fit"].condition.unique())
    scores=[]
    weights={}
    for t,part in rows.groupby("t"):
        for fold in range(6):
            held=regimes[fold::5] if fold<5 else []
            train=part[(part.role=="fit")&~part.condition.isin(held)]
            test=part[(part.role=="fit")&part.condition.isin(held)] if fold<5 else part[part.role=="dev"]
            assert not set(train.file)&set(test.file)
            q=1/(train.groupby("file").file.transform("size")*train.groupby("condition").file.transform("nunique")*
                 train.condition.nunique())
            s=np.einsum("i,ijk->jk",q.to_numpy(),m[train.index],optimize=True)
            for arm,ext in MODES.items():
                ids=list(range(LOCAL))+ext
                xx=s[np.ix_(ids,ids)]
                reg=.03*np.maximum(xx.diagonal(),xx.diagonal().mean()*.001)
                w=np.linalg.solve(xx+np.diag(reg)+np.eye(len(ids))*1e-16,s[ids,TARGET:])
                weights[f"t{t}_fold{fold}_{arm}"]=w.astype("float32")
                for batch in groups(test.index.to_numpy(),12):
                    mat=m[batch]
                    a=mat[:,ids]
                    dot=np.einsum("fc,nfc->n",w,a[:,:,TARGET:])/40
                    power=np.einsum("nfg,gc,fc->n",a[:,:,ids],w,w,optimize=True)/40
                    scores.append(rows.loc[batch].assign(arm=arm,fold=fold,power=power,dot=dot,gain=2*dot-power))
    return pd.concat(scores,ignore_index=True),weights


if __name__=="__main__":
    configure("cuda")
    model=Forecast()
    draw=IssuedDraw(model.gain.path.native.native)
    model.gain.path.native=draw
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev")
    dv,dm=gather(model,draw,dev,"dev",42)
    out=[]
    for seed in (42,7):
        idx,m=gather(model,draw,source,"fit",seed)
        part,weights=evaluate(pd.concat((idx,dv.assign(seed=seed)),ignore_index=True),np.concatenate((m,dm)))
        del m
        out.append(part)
        np.savez_compressed(ROOT/"weights"/f"full_residual_tangent_context_{seed}.npz",**weights)
        print("scored",seed,flush=True)
    d=pd.concat(out,ignore_index=True)
    p=ROOT/"results"
    d.to_csv(p/"full_residual_tangent_context_records.csv.gz",index=False)
    keys=["role","seed","t","arm"]
    re=d.groupby(keys+["condition","file"])[["dot","power","gain","mse"]].mean().groupby(keys+["condition"]).mean()
    macro=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s=pd.concat((re,macro)).reset_index()
    s["gain_pct"]=100*s.gain/s.mse
    s.to_csv(p/"full_residual_tangent_context_summary.csv",index=False)
    print(s.query('condition=="equal_Re"').pivot_table(index=["role","seed","t"],columns="arm",values="gain_pct").round(3).to_string())
