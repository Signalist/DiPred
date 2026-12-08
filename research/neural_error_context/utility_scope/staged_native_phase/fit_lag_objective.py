"""Train the actual staged forecast with measured lag-one error supervision."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from audit_exact_originals import draws, interval
from causal_transport import OUT as CAUSAL, CausalHead, banks
from fit_block_state import SEEDS
from fit_continuous import STAGES, edges
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, points, save, trusted
from fit_shear_transfer import OUT as SCHEDULE
from kinematics_data import digest
from score_phase import pairs

from fit_phase_order import HERE, METRICS, OUT as PHASE, conditions

OUT = HERE/"lag_objective_fit"
LAM = .25
DIRECT = "causal_direct"
ARMS = ("ordered_lag1","reflected_lag1")
RISK_AXES = (1,2,3,4)


def gradient_terms(full,increment,model):
    parameters=tuple(model.parameters())
    a=torch.autograd.grad(full,parameters,retain_graph=True,allow_unused=True)
    b=torch.autograd.grad(increment,parameters,retain_graph=True,allow_unused=True)
    dot=sum((u.detach()*v.detach()).sum() for u,v in zip(a,b) if u is not None and v is not None)
    a_norm=sum(u.detach().square().sum() for u in a if u is not None).sqrt()
    b_norm=sum(v.detach().square().sum() for v in b if v is not None).sqrt()
    cos=dot/(a_norm*b_norm).clamp_min(1e-20)
    return (a_norm,b_norm,b_norm/a_norm.clamp_min(1e-20),cos)


def optimize(folder,p,y,w,lag_scale,draw,seed,stamp):
    if (folder/"receipt.json").is_file():
        assert trusted(folder,"train.csv")["definition"]==stamp
        return
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    model=CausalHead(p.features.phase.shared.shape[1]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.001)
    start,trace,gradients=perf_counter(),[],[]
    for step,rows in enumerate(draw,1):
        idx=torch.as_tensor(rows,device=y.device)
        out,d,state=model(p,idx,DIRECT)
        e=out-y[idx]
        risk=e.square().mean((1,3,4))
        lag=e.diff(dim=2).square().mean(RISK_AXES)
        point=(risk.mean(1)/w[idx]).mean()
        adjacent=(lag/lag_scale[idx]).mean()
        loss=point+LAM*adjacent
        opt.zero_grad(set_to_none=True)
        if step in (1,2) or step%30==0:
            measure=gradient_terms(point,LAM*adjacent,model)
            gradients.append([step,*torch.stack(measure).cpu().tolist()])
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        internal=model.initialize.weight.grad.norm()
        if step==1:
            assert torch.equal(out,p.anchor[idx]) and model.decode[-1].weight.grad.norm()>0
        if step==2:
            assert internal>0 and model.transition.weight.grad.norm()>0
        opt.step()
        assert torch.equal(out[:,:,0],p.anchor[idx,:,0]) and d.mean(2).abs().max()<3e-6
        trace.append([step,perf_counter()-start,*torch.stack((loss,point,adjacent,LAM*adjacent,risk.mean(),lag.mean(),
                     risk[:,0].mean(),risk[:,:5].mean(),risk[:,-5:].mean(),d.square().mean(),state.var(),grad,internal)).detach().cpu().tolist()])
        if step in STAGES:
            torch.save(model.state_dict(),folder/f"step{step}.pt")
    names=("step","seconds","loss","normalized_point","normalized_lag1","weighted_lag1","mse","lag1","first","early5","late5",
           "increment_energy","state_variance","gradient","initial_gradient")
    book=pd.DataFrame(trace,columns=names)
    gradient=pd.DataFrame(gradients,columns=("step","point_norm","weighted_lag1_norm","lag1_to_point","cosine"))
    assert np.isfinite(book.to_numpy()).all() and np.isfinite(gradient.to_numpy()).all()
    book.to_csv(folder/"train.csv",index=False)
    gradient.to_csv(folder/"gradient_parts.csv",index=False)
    save(folder,definition=stamp,steps=len(draw),parameters=sum(v.numel() for v in model.parameters()),weight=LAM,
         new_native_denoises=0,new_confirmation_opened=0)


def prepare():
    p,w,y,known,ident=banks()
    from build_relative_source import OUT as FOLD

    trusted(FOLD,"folds.csv.gz")
    rows=pd.read_csv(FOLD/"folds.csv.gz")
    e=y-p.anchor
    terms=np.stack([v.detach().cpu().numpy() for v in (e.square().mean(RISK_AXES),e.diff(dim=2).square().mean(RISK_AXES))],1)
    assert len(rows)==len(e)
    t=rows.assign(base_point=terms[:,0],base_lag1=terms[:,1]).groupby(["domain","file"])[["base_point","base_lag1"]].mean()
    mean=t.groupby(level=0).mean()
    mean["ratio"]=mean.base_lag1/mean.base_point
    mean.reset_index().to_csv(OUT/"source_metric_scales.csv",index=False)
    scaled=w*y.new_tensor(rows.domain.map(mean.ratio).to_numpy())
    p_alt,_=conditions(p)
    source={ARMS[0]:p,ARMS[1]:p_alt["paired_reflection"]}
    dev={a:[] for a in ARMS}
    for r,b,q in known:
        av,_=conditions(q)
        dev[ARMS[0]].append((r,b,q))
        dev[ARMS[1]].append((r,b,av["paired_reflection"]))
    folder=OUT/"definition.json"
    write(folder,dict(code=digest(Path(__file__)),protocol=digest(HERE/"LAG_OBJECTIVE.md"),banks=ident,weight=LAM,
                      phase_code=digest(HERE/"fit_phase_order.py"),scales=digest(OUT/"source_metric_scales.csv")))
    return source,w,y,scaled,dev,digest(folder)


def run(seed,source,w,y,lag_scale,known,stamp):
    root=OUT/str(seed)
    root.mkdir(exist_ok=True)
    schedule=SCHEDULE/str(seed)
    trusted(schedule,"draws.csv.gz")
    draw=pd.read_csv(schedule/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    spec=root/"definition.json"
    write(spec,dict(prepare=stamp,draw=digest(schedule/"draws.csv.gz"),seed=seed))
    logs,transition,ident=[],[],{}
    for arm in ARMS:
        p=source[arm]
        folder=root/arm
        optimize(folder,p,y,w,lag_scale,draw,seed,digest(spec))
        ident[arm]=digest(folder/"receipt.json")
        for step in STAGES:
            trusted(folder,f"step{step}.pt")
            net=CausalHead(p.features.phase.shared.shape[1]).cuda().eval()
            net.load_state_dict(torch.load(folder/f"step{step}.pt",weights_only=True,map_location="cpu"))
            with torch.inference_mode():
                for rows,b,q in known[arm]:
                    idx=torch.arange(len(rows),device=q.anchor.device)
                    velocity=torch.cat([net(q,g,DIRECT)[0].cpu() for g in idx.split(12)])
                    base=q.anchor.cpu()
                    assert torch.equal(velocity[:,:,0],base[:,:,0])
                    output_rows(logs,rows,arm,step,seed,velocity,b["y"],base)
                    transition.extend(edges(rows,base,velocity,b["y"],arm,step,seed))
        print(seed,arm,"complete",flush=True)
    pd.DataFrame(logs).to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(transition,ignore_index=True).to_csv(root/"edges.csv.gz",index=False,compression=GZIP)
    save(root,definition=digest(spec),fits=ident,updates=len(ARMS)*len(draw),new_native_denoises=0,new_confirmation_opened=0)


def compare(seeds,folder):
    folder.mkdir(exist_ok=True)
    frames=[]
    for seed in seeds:
        for source,name,labels in (
            (OUT/str(seed),"physical_leads.csv.gz",ARMS),
            (CAUSAL/str(seed),"causal_direct_physical.csv.gz",(DIRECT,)),
            (PHASE/str(seed),"physical_leads.csv.gz",("paired_reflection",)),
        ):
            trusted(source,name)
            f=pd.read_csv(source/name,low_memory=False)
            frames.append(f[f.arm.isin(labels)])
    raw=pd.concat(frames,ignore_index=True)
    assert raw.groupby(["input_sha256","arm","seed","checkpoint"]).lead.nunique().eq(20).all()
    keys=["domain","panel","checkpoint","seed","arm","file"]
    p=points(raw).assign(seed=lambda z:z.seed.astype(str)).groupby(keys)[METRICS].mean().reset_index()
    table=pd.concat((p,p.assign(seed="mean_seed").groupby(keys)[METRICS].mean().reset_index()),ignore_index=True)
    table.to_csv(folder/"files.csv.gz",index=False,compression=GZIP)
    table.groupby(keys[:-1])[METRICS].mean().reset_index().to_csv(folder/"absolute.csv",index=False)
    a=raw[raw.checkpoint.eq(480)].groupby(["domain","panel","arm","lead","file"]).mse.mean()
    a.groupby(level=[0,1,2,3]).mean().reset_index().to_csv(folder/"curves.csv",index=False)

    reports,exact,rng=[],{},np.random.default_rng(50748)
    targets=((ARMS[0],DIRECT),(ARMS[0],ARMS[1]),(ARMS[1],"paired_reflection"))
    for (d,p,check,seed),v in table.groupby(keys[:4]):
        tab=v.set_index(["arm","file"])
        for first,second in targets:
            u,k=(tab.xs(j,level="arm") for j in (first,second))
            assert u.index.equals(k.index)
            np.testing.assert_allclose(u["first"],k["first"],atol=1e-10,rtol=2e-6)
            for m in METRICS[:-1]:
                r=pairs(u,k,m,rng)
                if r and d!="source" and seed=="mean_seed":
                    n=len(u)
                    if n not in exact:
                        exact[n]=draws(n)
                    lo,hi=interval(u[m].to_numpy(),k[m].to_numpy(),*exact[n])
                    r.update(group_lo=lo,group_hi=hi)
                if r:
                    reports.append(dict(domain=d,panel=p,checkpoint=check,seed=seed,arm=first,reference=second,metric=m,**r))
    frame=pd.DataFrame(reports)
    frame.to_csv(folder/"paired.csv",index=False)
    save(folder,code=digest(Path(__file__)),seeds=seeds,fits={s:digest(OUT/str(s)/"receipt.json") for s in seeds},
         new_native_denoises=0,new_confirmation_opened=0)
    print(frame.query('domain!="source" and checkpoint==480 and seed=="mean_seed" and metric in ["mse","dynamic","lag1"]')
          [["panel","arm","reference","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=[42])
    parser.add_argument("--score-only",action="store_true")
    parser.add_argument("--output",type=Path,default=HERE/"lag_screen")
    args=parser.parse_args()
    setup()
    OUT.mkdir(exist_ok=True)
    if not args.score_only:
        common=prepare()
        for seed in args.seeds:
            run(seed,*common)
    compare(args.seeds,args.output)
