"""Fit and evaluate correction confidence at the original physical velocity target."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from cf_archive import HERE, SEEDS, read_cache
from confidence_model import Confidence, correction, input_fields
from cylinder_data import BASE, HISTORY, ID
from fit_cylinder_state import normalization, schedule, verify_clock
from fit_material import METRICS, set_device
from kinematics_data import digest
from motion_controls import RESULTS as MOTION
from physical_metrics import rows

OUT=HERE/"results"
STEPS=(240,480)
MODES={
    "aligned":("support","aligned",True),
    "delayed":("support","delayed",True),
    "motion":("support","motion",True),
    "observed":("support","observed",True),
    "pure":("pure_motion","observed",True),
    "in_fit":("support","aligned",False),
}
CLOCKS={"oof_clock":("support",True),"fit_clock":("support",False),"pure_clock":("pure_motion",True)}
SCORE=("mse","first","early5","late5","dynamic","mean_field","lag1","lag4")
PAIR_ARMS=("aligned","observed","pure","oof_clock")
LABELS=dict(native="Native",spatial_midpoint="Frozen spatial point",frozen_motion="Frozen motion state",
            aligned="Error-conditioned",observed="Observation-conditioned",oof_clock="Fitted lead weights",
            pure="Calibrated motion-only",frozen_pure="Frozen motion-only")


def legal(bank):
    return {k:v for k,v in bank.items() if k!="y"}


def tag(family, seed, out_of_fold):
    return f"{family}_{seed}" + ("_oof" if out_of_fold else "")


def clock_weights(delta, error, index):
    d2=delta.square().mean((1,3,4)).cpu().numpy()
    de=(delta*error).mean((1,3,4)).cpu().numpy()
    df=pd.DataFrame(dict(rate=np.repeat(index.rate.to_numpy(),20),file=np.repeat(index.file.to_numpy(),20),
                         lead=np.tile(np.arange(20),len(index)),energy=d2.reshape(-1),inner=de.reshape(-1)))
    by=df.groupby(["rate","file","lead"])[["energy","inner"]].mean().groupby(level=["rate","lead"]).mean()
    ratio=(by.inner/by.energy.clip(lower=1e-14)).clip(0,2)
    return {int(r):v.tolist() for r,v in ratio.groupby(level="rate")}


def clock_apply(weight, index, center, delta):
    v=center.new_tensor([weight[int(r)] for r in index.rate])
    return correction(center,delta,v[:,None,:,None,None]),v[:,None,:,None,None]


def train(inputs, delta, center, y, order, seed, scales, mode, folder):
    torch.manual_seed(seed)
    head=Confidence().cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.0005)
    entries, checkpts = [],{}
    c,f=inputs
    for step,i in enumerate(order,1):
        opt.zero_grad(set_to_none=True)
        g=head(c[i],f[i])
        assert g.isfinite().all()
        value=correction(center[i],delta[i],g)
        if step==1:
            assert torch.equal(value,center[i]+delta[i])
        e=value-y[i]
        physical=e.square().mean((1,3,4))
        loss=(physical.mean(1)/scales[i]).mean()
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(head.parameters(),3.)
        supports=head.support.weight.grad.norm()
        current=head.query.weight.grad.norm()
        if step==4:
            assert supports>0 and current>0
        opt.step()
        with torch.no_grad():
            z=torch.stack((loss,physical.mean(),physical[:,0].mean(),physical[:,:5].mean(),physical[:,-5:].mean(),
                           (e-e.mean(2,keepdim=True)).square().mean(),
                           g.mean(),g[:,:,0].mean(),g.var(),grad,supports,current)).cpu().tolist()
        assert np.isfinite(z).all()
        entries.append((step,*z))
        if step in STEPS:
            path=folder/f"{mode}_{step}.pt"
            torch.save(head.state_dict(),path)
            checkpts[str(step)]=digest(path)
            print(seed,mode,step,"MSE",round(z[1],9),flush=True)
    names=("update","loss","physical_mse","first","early5","late5","dynamic","gain","first_gain","gain_variance",
           "grad","support_grad","query_grad")
    pd.DataFrame(entries,columns=names).to_csv(folder/f"{mode}_training.csv",index=False)
    return dict(weights=checkpts,parameters=sum(x.numel() for x in head.parameters()),delta_unchanged_at_start=True,
                first_active_gradients=entries[3][-2:])


def restore(folder, mode, checkpoint, proof):
    p=folder/f"{mode}_{checkpoint}.pt"
    assert digest(p)==proof["weights"][str(checkpoint)]
    model=Confidence().cuda().eval()
    model.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
    return model


@torch.inference_mode()
def process(head, x, center, d):
    a,b=x
    scale=torch.cat([head(c,f) for c,f in zip(a.split(8),b.split(8))])
    return correction(center,d,scale),scale


def file_risks(bank, ix, prepared, stored, seeds, fitted):
    center,y=bank[BASE],bank["y"]
    p=[*ID]
    records=ix[p].to_dict("records")
    references=("native",BASE,HISTORY,"history_endpoint","native_endpoint","simple_refit","prior_final",
                "ordinary_logit","empirical","fforma6")
    scores,gains=[],[]
    for seed in seeds:
        seed_claim=fitted[str(seed)]
        folder=OUT/str(seed)
        for step in STEPS:
            result={a:bank[a] for a in references}
            for arm,family in (("frozen_motion","support"),("frozen_pure","pure_motion")):
                result[arm]=center+stored[tag(family,seed,False)]
            for mode,(family,_,_) in MODES.items():
                d=stored[tag(family,seed,False)]
                m=restore(folder,mode,step,seed_claim["heads"][mode])
                result[mode],a=process(m,prepared[seed][mode],center,d)
                gains.extend(gain_rows(records,mode,seed,step,a))
            for mode,(family,_) in CLOCKS.items():
                d=stored[tag(family,seed,False)]
                result[mode],a=clock_apply(seed_claim["clock"][mode],ix,center,d)
                gains.extend(gain_rows(records,mode,seed,step,a))
            for name,v in result.items():
                raw=rows(records,name,v,y,center)
                scores.extend(dict(r,checkpoint=step,seed=seed) for r in raw)
    return pd.DataFrame(scores),pd.DataFrame(gains)


def gain_rows(k, mode, seed, checkpoint, g):
    window = g.mean((1,3,4))
    std = g.std((1,3,4),unbiased=False)
    a = torch.stack((window,std),dim=-1).cpu().tolist()
    return [dict(row,arm=mode,seed=seed,checkpoint=checkpoint,lead=t+1,gain_mean=gm,gain_std=gs)
            for row,v in zip(k,a) for t,(gm,gs) in enumerate(v)]


def report(raw, gain):
    shapes=["panel","rate","checkpoint","role","domain","file","arm"]
    keys=[*ID,"checkpoint","seed","arm"]
    assert not raw.duplicated([*keys,"lead"]).any()
    assert raw.groupby(keys).lead.nunique().eq(20).all()
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False)
    gain.to_csv(OUT/"learned_scales.csv.gz",index=False)
    m=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                 late5=raw.mse.where(raw.lead.ge(16)))
    by_seed=m.groupby([*shapes,"seed"])[list(METRICS)].mean()
    by_seed.to_csv(OUT/"physical_by_seed_file.csv")
    f=by_seed.groupby(level=shapes).mean().reset_index()
    clock=raw[(raw.rate.eq(1)&raw.lead.mod(2).eq(0))|(raw.rate.eq(2)&raw.lead.le(10))].copy()
    clock["common_lead"]=np.where(clock.rate.eq(1),clock.lead//2,clock.lead)
    clock.to_csv(OUT/"exact_clock.csv.gz",index=False)
    exact=clock.groupby([*shapes,"seed"]).mse.mean().groupby(level=shapes).mean().reset_index()
    tests=[]
    for name,part,metrics in (("whole",f,SCORE),("common_clock",exact,("mse",))):
        for (panel,rate,at),g in part.groupby(shapes[:3]):
            for arm in PAIR_ARMS:
                for ref in sorted(set(g.arm)-{arm}):
                    sel=g[g.arm.isin((arm,ref))]
                    pos=sel.groupby("arm")
                    for metric in metrics:
                        b=paired(sel,metric,"arm",arm,ref)
                        a=pos[metric].mean()
                        tests.append(dict(panel=panel,rate=rate,checkpoint=at,scope=name,arm=arm,reference=ref,metric=metric,
                                           absolute=a[arm],ref_absolute=a[ref],**b))
    pd.DataFrame(tests).to_csv(OUT/"paired.csv",index=False)
    curve=raw.groupby([*shapes,"seed","lead"]).mse.mean().groupby(level=["panel","rate","checkpoint","arm","lead"]).mean().reset_index()
    curve.to_csv(OUT/"curves.csv",index=False)
    for (panel,rate),g in curve[curve.checkpoint.eq(STEPS[-1])].groupby(["panel","rate"]):
        p=g.pivot(index="lead",columns="arm",values="mse")
        assert list(p.index)==list(range(1,21))
        render(p,LABELS,OUT/f"{panel}_rate{rate}")
    return len(clock)


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    panels=iter(read_cache())
    panel,train_bank,idx,moves=next(panels)
    assert panel=="fit" and (len(idx),idx.file.nunique())==(224,28)
    fixed={int(r):x for r,x in json.loads((MOTION/"receipt.json").read_text())["input_scale"].items()}
    center,y=train_bank[BASE],train_bank["y"]
    scale_labels,scale=normalization(train_bank,idx)
    developed={}
    case={k:v[:2] for k,v in train_bank.items()}
    a=input_fields(case,moves["support_42_oof"][:2],idx.iloc[:2],"aligned",fixed)
    b=input_fields(dict(case,y=torch.full_like(case["y"],float("nan"))),moves["support_42_oof"][:2],idx.iloc[:2],"aligned",fixed)
    assert all(torch.equal(f,g) for f,g in zip(a,b))
    for seed in SEEDS:
        order=schedule(idx,seed,STEPS[-1])
        folder=OUT/str(seed)
        folder.mkdir(exist_ok=True)
        clocks={mode:clock_weights(moves[tag(family,seed,oof)],y-center,idx) for mode,(family,oof) in CLOCKS.items()}
        heads={}
        for mode,(family,evidence,oof) in MODES.items():
            delta=moves[tag(family,seed,oof)]
            ctx=input_fields(legal(train_bank),delta,idx,evidence,fixed)
            heads[mode]=train(ctx,delta,center,y,order,seed,scale,mode,folder)
        assert len({v["parameters"] for v in heads.values()})==1
        developed[str(seed)]=dict(heads=heads,clock=clocks,draws=hashlib.sha256(np.stack(order).tobytes()).hexdigest())
    physical,gains=[],[]
    for role,bank,table,issued in panels:
        assert set(idx.file).isdisjoint(set(table.file))
        verify_clock(table,bank)
        obs=legal(bank)
        input_set={s:{mode:input_fields(obs,issued[tag(family,s,False)],table,evidence,fixed)
                      for mode,(family,evidence,_) in MODES.items()} for s in SEEDS}
        records,tuning=file_risks(bank,table,input_set,issued,SEEDS,developed)
        physical.append(records)
        gains.append(tuning)
        print(role,len(table),"evaluated",flush=True)
    raw=pd.concat(physical,ignore_index=True)
    profiles=pd.concat(gains,ignore_index=True)
    clock=report(raw,profiles)
    receipt=dict(code=digest(Path(__file__)),model=digest(HERE/"confidence_model.py"),
                 source_archive=digest(HERE/"archive_receipt.json"),seeds=list(SEEDS),fit_windows=len(idx),
                 original_fit_files=idx.file.nunique(),scale=scale_labels,snapshots=list(STEPS),models=developed,
                 physical_leads=len(raw),clock_rows=clock,gain_rows=len(profiles),native_calls=0,independent_confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("All three confidence seeds verified on",len(raw),"physical lead records",flush=True)


if __name__=="__main__":
    main()
