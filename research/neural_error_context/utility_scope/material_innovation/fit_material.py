"""Fitting and per-file verification in the original 20-to-20 point protocol."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from episode_data import Support
from fit_modal import schedule
from frozen_inputs import dependencies, load_activity, load_registered
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import device, digest
from material import ANCHOR, ARMS, HERE, HISTORY, HISTORY_ARMS, Innovation, OUT, raw_fields
from physical_metrics import rows
from projected_phase import short_issues
from readout_data import FIT, VALID
from score_directions import IDS
from state_data import CHECKPOINT

REFERENCES = ("native",ANCHOR,"prior_final",HISTORY,"ordinary_logit","fforma6","empirical","persistence","past_mean")
METRICS = ("mse","dynamic","mean_field","lag1","lag4","first","early5","late5","fluctuation",
           "target_fluctuation","fluct_corr","energy","dot")
LABELS = dict(native="Native DiPred",simple_refit="SimpleRes",prior_final="Strong point",
              strong_state_history="Strong history",ordinary_logit="Ordinary combination",
              empirical="Inverse-error weighting",fforma6="FFORMA",
              native_material="Moving recurrent",native_parallel="Matched parallel",native_fixed="Fixed-grid recurrent",
              history_material="Moving history increment",history_standalone="History-only refit",
              wrong_time="Wrong-time Native",motion_context="Observed motion context")
DEV = ("native_material","native_parallel","native_fixed","history_material","wrong_time","motion_context")


def set_device():
    device()
    native_defaults()
    torch.backends.cudnn.benchmark=False


@torch.inference_mode()
def banks():
    helper, hist = Support(),XOnlyCenter()
    subsets = (load_registered(FIT,hist,helper),load_activity("fit"),
               load_registered(VALID,hist,helper),load_activity("development"))
    data,index,source = map(list,zip(*subsets))
    assert [len(g) for g in index] == [2199,90,372,42]
    train=set.union(*(set(zip(p.domain,p.file)) for p in index[:2]))
    held=set.union(*(set(zip(p.domain,p.file)) for p in index[2:]))
    assert train.isdisjoint(held)
    for j,(pack,labels) in enumerate(zip(data,index)):
        x = pack["x"]
        pieces = [short_issues(z.contiguous(),helper) for z in x.split(24)]
        pack["support"] = torch.cat(pieces)
        pack["persistence"] = x[:,:,-1:].expand_as(x)
        pack["past_mean"] = x.mean(2,keepdim=True).expand_as(x)
        labels["panel"] = "activity" if j%2 else "canonical"
        if j%2==0:
            labels["stratum"] = "canonical"
        print(labels.panel.iloc[0],len(labels),"registered X-only descriptors",flush=True)
    return data,index,source


def base_key(arm):
    return HISTORY if arm=="history_standalone" else ANCHOR


def inputs(pack,ids,arm):
    x,h,e = [pack[k][ids] for k in ("x",HISTORY,"support")]
    native = None if arm in HISTORY_ARMS else pack["native"][ids]
    proxy = pack["empirical"][ids] if arm in HISTORY_ARMS else None
    return raw_fields(arm,x,native,h,proxy,e)


def output(model,field,arm):
    ctx,sequence,geom,unit = field
    with torch.autocast("cuda",dtype=torch.bfloat16):
        difference, state, forcing = model(ctx,sequence,geom,arm)
    return unit*difference,state,forcing


def fixed_scales(pool,index):
    deviance = (pool[ANCHOR]-pool["y"]).square().mean((1,2,3,4)).cpu().numpy()
    return index.assign(unit=deviance).groupby(["domain","file"]).unit.mean().groupby(level=0).mean().clip(
        lower=2e-8).to_dict()


def small_real_check(pool,labels,destination):
    torch.manual_seed(42)
    ix=labels.query('stratum=="transition" and domain=="source"').index.to_numpy()[:4]
    assert len(ix)==4
    core = Innovation().cuda()
    fit = torch.optim.AdamW(core.parameters(),lr=.0015)
    arm="native_material"
    f = inputs(pool,ix,arm)
    anchor=pool[ANCHOR][ix]
    target=pool["y"][ix]
    # Exchanging target values cannot alter the feature tensors used by the live path.
    replaced=dict(pool,y=pool["y"].flip(0)+.1)
    assert all(torch.equal(a,b) for a,b in zip(f,inputs(replaced,ix,arm)))
    assert not torch.equal(target,replaced["y"][ix])
    forbidden=dict(pool,native=torch.full_like(pool["native"],float("nan")))
    for mode in HISTORY_ARMS:
        assert all(torch.equal(a,b) for a,b in zip(inputs(pool,ix,mode),inputs(forbidden,ix,mode)))
    init,state,source=output(core,f,arm)
    assert torch.count_nonzero(init)==0 and state.var()>0 and source.var()>0
    assert torch.equal(output(core,f,"native_parallel")[0],init)
    raw=[]
    for step in range(56):
        d,z,src=output(core,f,arm)
        loss=((target-anchor-d)/.02).square().mean()
        fit.zero_grad(set_to_none=True)
        loss.backward()
        g=float(core.state.weight.grad.norm())
        first=float((target[:,:,0]-anchor[:,:,0]-d[:,:,0]).square().mean())
        raw.append(dict(step=step,loss=float(loss),state_gradient=g,first_mse=first))
        fit.step()
    assert raw[3]["state_gradient"]>0 and raw[-1]["loss"]<.88*raw[0]["loss"]
    trial=dict(initial_loss=raw[0]["loss"],
               last_loss=raw[-1]["loss"],third_internal_gradient=raw[3]["state_gradient"],
               actual_sample_windows=len(ix),withheld_target_invariance=True,history_input_nan_invariance=True,
               zero_initial_correction=True)
    pd.DataFrame(raw).to_csv(destination/"smoke_fit.csv",index=False)
    (destination/"smoke.json").write_text(json.dumps(trial,indent=2)+"\n")
    print("Actual small check",trial,flush=True)
    return trial


def train(root,arm,pools,indexes,divisors,draws,seed,checkpoints):
    torch.manual_seed(seed)
    net=Innovation().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0005)
    trace=[]
    ledger=hashlib.sha256()
    heads={}
    reference=base_key(arm)
    start=time.monotonic()
    for t,(a,b) in enumerate(draws,1):
        parents=(a,b)
        for idx in parents:
            ledger.update(idx.astype(np.int64).tobytes())
        f=[torch.cat(bucket) for bucket in zip(*(inputs(p,i,arm) for p,i in zip(pools,parents)))]
        p,y=[torch.cat([pool[k][ids] for pool,ids in zip(pools,parents)]) for k in (reference,"y")]
        units=torch.cat([u[ids] for u,ids in zip(divisors,parents)])
        delta,z,source=output(net,f,arm)
        if t==1:
            assert torch.equal(p+delta,p)
        err=p+delta-y
        per=err.square().mean((1,3,4))
        loss=(per.mean(1)/units).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        internal=net.state.weight.grad.norm()
        opt.step()
        with torch.no_grad():
            v=per.mean(0)
            v0=torch.stack((loss,grad,internal,z.var(dim=1).mean(),source.var(dim=1).mean(),delta.square().mean(),
                            (delta*(y-p)).mean(),v.mean(),v[0],v[:5].mean(),v[-5:].mean()))
            p_cpu=v0.cpu().tolist()
        assert np.isfinite(p_cpu).all(),(arm,t)
        trace.append([t,*p_cpu])
        if t==3:
            assert float(internal)>0
        if t in checkpoints:
            path=root/f"{arm}_{t}.pt"
            torch.save(net.state_dict(),path)
            heads[str(t)]=digest(path)
            print(arm,t,"physical mse",p_cpu[7],"seconds",round(time.monotonic()-start,2),flush=True)
    cols=("update","loss","gradient","step_gradient","state_variance","forcing_variance","correction_energy",
          "dot","mse","first","early5","late5")
    pd.DataFrame(trace,columns=cols).to_csv(root/f"{arm}_training.csv",index=False)
    return dict(weights=heads,arm=arm,anchor=reference,parameters=sum(p.numel() for p in net.parameters()),
                updates=len(draws),presentations=sum(len(a)+len(b) for a,b in draws),
                identical_blocks_sha=ledger.hexdigest(),fit_seconds=time.monotonic()-start)


def model_from(path):
    net=Innovation().cuda().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net


@torch.inference_mode()
def score(root,pools,indexes,training,checkpoints):
    frames=[]
    for step in checkpoints:
        nets = {}
        for arm in training:
            path=root/f"{arm}_{step}.pt"
            assert digest(path)==training[arm]["weights"][str(step)]
            nets[arm]=model_from(path)
        for data,index in zip(pools,indexes):
            result=[]
            for a in range(0,len(index),12):
                i=np.arange(a,min(a+12,len(index)))
                y=data["y"][i]
                tags=index.iloc[i].to_dict("records")
                for name in REFERENCES:
                    result.extend(rows(tags,name,data[name][i],y,data[ANCHOR][i]))
                for arm,net in nets.items():
                    f=inputs(data,i,arm)
                    d,_,_=output(net,f,arm)
                    anchor=data[base_key(arm)][i]
                    result.extend(rows(tags,arm,anchor+d,y,anchor))
            frame=pd.DataFrame(result)
            frame["checkpoint"]=step
            frames.append(frame)
            print(index.panel.iloc[0],step,"scored raw physical leads",len(frame),flush=True)
    return pd.concat(frames,ignore_index=True)


def report(table,root):
    table.to_csv(root/"physical_leads.csv.gz",index=False)
    common = [*IDS,"stratum","panel","checkpoint","arm"]
    frame = table.groupby(common+["lead"],sort=False).first().reset_index()
    frame["early5"]=frame.mse.where(frame.lead.le(5))
    frame["late5"]=frame.mse.where(frame.lead.ge(16))
    frame["first"]=frame.mse.where(frame.lead.eq(1))
    window=frame.groupby(common)[list(METRICS)].mean().reset_index()
    file_keys=["panel","checkpoint","domain","stratum","role","rate","file","arm"]
    files=window.groupby(file_keys)[list(METRICS)].mean().reset_index()
    files.to_csv(root/"files.csv.gz",index=False)
    claims=[]
    cols=file_keys[:4]
    by_file = files.groupby([*cols,"file","arm"])[list(METRICS)].mean().reset_index()
    by_file.groupby([*cols,"arm"])[list(METRICS)].mean().to_csv(root/"absolute.csv")
    for labels,p in files.groupby(cols):
        for ref in sorted(set(p.arm)-{"native_material"}):
            for key in ("mse","dynamic","mean_field","lag1","lag4","first","early5","late5","fluctuation"):
                sc=paired(p[p.arm.isin(("native_material",ref))],key,"arm","native_material",ref)
                if sc:
                    claims.append(dict(zip(cols,labels),reference=ref,metric=key,**sc))
    pd.DataFrame(claims).to_csv(root/"paired.csv",index=False)
    final = table[table.checkpoint.eq(int(table.checkpoint.max()))]
    avgfile = final.groupby([*cols,"file","rate","arm","lead"]).mse.mean().groupby(
        level=[*cols,"file","arm","lead"]).mean()
    curve=avgfile.groupby(level=[*cols,"arm","lead"]).mean().reset_index()
    curve.to_csv(root/"curves.csv",index=False)
    for (which,_,dom,stratum),g in curve.groupby(cols):
        m=g.pivot(index="lead",columns="arm",values="mse")
        assert m.index.tolist()==list(range(1,21))
        show={a:LABELS[a] for a in ("native",ANCHOR,"prior_final",HISTORY,"native_material","native_parallel",
                                    "native_fixed","history_material") if a in m}
        render(m,show,root/f"{which}_{dom}_{stratum}")


def main(args):
    set_device()
    root = args.out/str(args.seed)
    root.mkdir(parents=True,exist_ok=True)
    pools,index,source=banks()
    smoke=small_real_check(pools[1],index[1],root)
    if args.smoke:
        return
    checkpoints=tuple(sorted({args.steps,*[n for n in (120,) if n<args.steps]}))
    chosen=tuple(args.arms)
    criteria=fixed_scales(pools[0],index[0])
    divisors=[torch.tensor([criteria[k] for k in labels.domain],device="cuda") for labels in index[:2]]
    draws=schedule(index[0],index[1],args.steps,args.seed)
    if args.eval_only:
        training=json.loads((root/"fit.json").read_text())["training"]
        assert set(training)==set(chosen)
    else:
        training={}
        for arm in chosen:
            training[arm]=train(root,arm,pools[:2],index[:2],divisors,draws,args.seed,checkpoints)
    ident=dict(code=digest(Path(__file__)),model=digest(HERE/"material.py"),native_checkpoint=digest(CHECKPOINT),
               upstream=source,training=training,fixed_training_mse_scale=criteria,seed=args.seed,
               checkpoints=list(checkpoints),training_windows=[len(t) for t in index[:2]],
               development_windows=[len(t) for t in index[2:]],smoke=smoke,source_dependencies=dependencies(),
               original_files_separated=True,confirmation_files_opened=0,fit_native_calls=0)
    (root/"fit.json").write_text(json.dumps(ident,indent=2)+"\n")
    table=score(root,pools[2:],index[2:],training,checkpoints)
    report(table,root)
    ident.update(physical_records=len(table),done=True)
    (root/"receipt.json").write_text(json.dumps(ident,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default=OUT,type=Path)
    p.add_argument("--seed",default=42,type=int)
    p.add_argument("--steps",default=360,type=int)
    p.add_argument("--arms",choices=ARMS,nargs="+",default=ARMS)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--eval-only",action="store_true")
    main(p.parse_args())
