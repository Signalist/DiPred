"""Train on freshly reconstructed own histories and checkpoint exact optimizer and RNG state."""
import argparse
import hashlib
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT,sha
from .data import CACHE,ROOT,Episodes,groups
from .full_residual import FullResidual,draw,name,weights
from .full_residual_phase_pairs import phase_losses,sample_pairs
from . import full_residual_rate
from flow import Native
from wake_audit.evaluate import configure


def atomic_save(obj,path):
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    torch.save(obj,tmp)
    os.replace(tmp,path)


class TruthDraws:
    """Read-through cache for the frozen model at measured histories in the source split only."""
    def __init__(self,native):
        self.native=native
        self.directory=CACHE/"full-residual-truth-draws"/sha(CHECKPOINT)[:16]
        self.directory.mkdir(parents=True,exist_ok=True)
        self.calls=0
        self.hits=0

    @torch.no_grad()
    def get(self,rows,t,h,b):
        if t==0:
            return b.detach()
        paths=[self.directory/(hashlib.sha256(r["file"].encode()).hexdigest()[:24]+f"_{r['start']+t}.pt") for r in rows]
        missing=[i for i,p in enumerate(paths) if not p.is_file()]
        if missing:
            exact=self.native(h[missing].contiguous()).cpu()
            for i,v in zip(missing,exact):
                atomic_save(v.clone(),paths[i])
        self.calls+=len(missing)*4
        self.hits+=len(paths)-len(missing)
        return torch.stack([torch.load(p,map_location="cpu") for p in paths]).to(h.device)


def random_batch(ds,rng,batch):
    counts=Counter(r["re"] for r in ds.rows)
    prob=np.array([1/counts[r["re"]] for r in ds.rows])
    choices=rng.choice(len(ds.rows),batch,p=prob/prob.sum())
    rows=[]
    for j in choices:
        r=ds.rows[j]
        start=int(rng.integers((r["frames"]-220)//4+1))*4
        rows.append(dict(r,start=start))
    return rows


@torch.inference_mode()
def validation(net,native,ds,rows):
    metrics=[]
    for batch in groups(rows,4):
        seq=ds.load(batch,200)
        x=seq[:,:,:20].contiguous()
        ctx=net.prepare(x)
        h=x
        for t in range(0,200,20):
            b,a,c=net.issue(native,ctx,h,t)
            h=(b+a+c).contiguous()
            y=seq[:,:,20+t:40+t]
            for r,(m,dc) in zip(batch,torch.stack(((h-y).square().mean((1,2,3,4)),
                                    (h-y).mean(2).square().mean((1,2,3))),1).cpu().tolist()):
                metrics.append((r["re"],r["file"],t,m,dc))
    tab=pd.DataFrame(metrics,columns=("condition","file","t","mse","dc"))
    def stats(s):
        return s.groupby(["condition","file"])[["mse","dc"]].mean().groupby("condition").mean().mean()
    primary=stats(tab[tab.t>=20])
    return dict(primary=float(primary.mse),dc=float(primary.dc),first=float(stats(tab[tab.t==0]).mse),
                tail=float(stats(tab[tab.t>=160]).mse))


def fit(args):
    seed=args.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng=np.random.default_rng(seed)
    native=Native()
    net=FullResidual(args.width,args.interaction,geometry=args.objective in ("warp","warpfirst"),architecture=args.architecture,target=args.objective).cuda()
    optim=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optim,args.steps,eta_min=.00016)
    train=Episodes("dipred","fit")
    dev=Episodes("dipred","dev")
    dev_rows=dev.cases(200,"dev")
    source_probe=[dict(r,start=0) for r in train.rows]
    cache=TruthDraws(native) if args.objective=="split" else None
    tag=name(args.width,args.interaction,args.objective,seed,args.variant)
    state=ROOT/"weights"/(tag+"_resume.pt")
    dst=weights(args.width,args.interaction,args.objective,seed,args.variant)
    cfg=dict(vars(args))
    cfg.pop("resume")
    if not args.variant:cfg.pop("variant")
    if args.architecture=="local":cfg.pop("architecture")
    if args.loss_units=="physical":cfg.pop("loss_units")
    if args.phase_pairs=="none":cfg.pop("phase_pairs")
    if args.rate_mode=="none":cfg.pop("rate_mode")
    progress=[]
    curves=[]
    start=0
    best=float("inf")
    used=offline=hits=0
    elapsed=0.
    if args.resume:
        ck=torch.load(state,map_location="cpu")
        if ck["config"]!=cfg:raise ValueError("training configuration differs from saved state")
        net.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optimizer"])
        schedule.load_state_dict(ck["schedule"])
        rng.bit_generator.state=ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start,best,curves,progress=ck["step"],ck["best"],ck["curve"],ck["progress"]
        used,offline,hits,elapsed=ck["backbone_sample_calls"],ck["extra_label_calls"],ck["cache_hits"],ck["seconds"]
    elif dst.exists() or state.exists():
        raise FileExistsError("checkpoint exists; pass --resume or use another registered configuration")
    code={f:sha(ROOT/f) for f in ("full_residual.py","full_residual_train.py","field_warp.py","full_residual_context.py","full_residual_support.py","full_residual_recurrence.py")}
    if args.architecture in ("resolution","resolutionbag"):
        code["full_residual_resolution.py"] = sha(ROOT/"full_residual_resolution.py")
    if args.phase_pairs != "none":
        code["full_residual_phase_pairs.py"] = sha(ROOT/"full_residual_phase_pairs.py")
    if args.rate_mode != "none":
        code["full_residual_rate.py"] = sha(ROOT/"full_residual_rate.py")
    tic=time.perf_counter()
    for step in range(start+1,args.steps+1):
        # Stages expose early, then late autonomous windows. The final stage
        # differentiates through the frozen sampler between consecutive model outputs.
        frac=step/args.steps
        net.position_only=args.objective=="warpfirst" and frac<=.25
        recent=0 if frac<=.12 else int(rng.integers(0,5 if frac<=.32 else 10))
        depth=1 if frac<=.32 else 2 if frac<=.77 or args.max_unroll==2 else 3
        depth=min(depth,args.max_unroll)
        recent=min(recent,10-depth)
        if args.rate_mode != "none":
            rows=full_residual_rate.sample_cases(train,rng,args.batch)
            seq=full_residual_rate.load_measured(train,rows,20*(recent+depth),args.rate_mode)
        else:
            rows=(random_batch(train,rng,args.batch) if args.phase_pairs=="none" else
                  sample_pairs(train.rows,rng,args.batch))
            seq=train.load(rows,20*(recent+depth))
        x=seq[:,:,:20].contiguous()
        ctx=net.prepare(x)
        h=x
        with torch.no_grad():
            for j in range(recent):
                b,a,c=net.issue(native,ctx,h,20*j)
                h=(b+a+c).contiguous()
        optim.zero_grad(set_to_none=True)
        loss=0.
        first_mse=last_mse=aux_value=0.
        for j in range(recent,recent+depth):
            t=20*j
            b,a,c=net.issue(native,ctx,h,t)
            h=(b+a+c).contiguous()
            y=seq[:,:,20+t:40+t]
            row_mse=(y-h).square().mean((1,2,3,4))
            mse=row_mse.mean()
            if j==recent:first_mse=float(mse.detach())
            last_mse=float(mse.detach())
            fit_weight=(.02/ctx[1].flatten()).square() if args.loss_units=="prefix" else torch.ones_like(row_mse)
            if args.phase_pairs == "none":
                loss+=(row_mse*fit_weight).mean()
            else:
                common,change=phase_losses(h,y,fit_weight)
                if args.phase_pairs == "change":
                    loss+=0.5*common+1.5*change
                else:
                    loss+=common+change
                aux_value+=float(change.detach())
            if cache is not None:
                measured=cache.get(rows,t,seq[:,:,t:t+20],b)
                em=y-measured
                eh=measured-b.detach()
                aux=(((a-em).square()+(c-eh).square()).mean((1,2,3,4))*fit_weight).mean()*.25
                loss+=aux
                aux_value+=float(aux.detach())
        loss=loss/(depth*.02**2)
        loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),2.))
        if not np.isfinite(grad):raise FloatingPointError((step,grad))
        optim.step()
        schedule.step()
        used+=len(rows)*(recent+depth)*4
        progress.append(dict(step=step,start_window=recent,unroll=depth,first_mse=first_mse,last_mse=last_mse,
                             aux=aux_value/depth,grad=grad,lr=schedule.get_last_lr()[0]))
        if step==1 or step%40==0:
            print("train",tag,step,round(first_mse,8),round(last_mse,8),flush=True)
        if step%args.validate==0 or step==args.steps:
            net.eval()
            d=validation(net,native,dev,dev_rows)
            s=validation(net,native,train,source_probe)
            net.train()
            curves.append(dict(step=step,**{"dev_"+k:v for k,v in d.items()},**{"train_"+k:v for k,v in s.items()}))
            if d["primary"]<best:
                best=d["primary"]
                atomic_save(dict(model=net.state_dict(),step=step,config=cfg,selection="equal_Re_dev_frames_21_200",
                                 dev=d,train=s,position_only=net.position_only,code_sha256=code,backbone_sha256=sha(CHECKPOINT)),dst)
            print("validate",tag,step,"dev",d,"source",s,flush=True)
        if step%40==0 or step==args.steps:
            atomic_save(dict(model=net.state_dict(),optimizer=optim.state_dict(),schedule=schedule.state_dict(),
                             config=cfg,step=step,best=best,curve=curves,progress=progress,code_sha256=code,
                             numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                             backbone_sample_calls=used,extra_label_calls=offline+(cache.calls if cache else 0),
                             cache_hits=hits+(cache.hits if cache else 0),seconds=elapsed+time.perf_counter()-tic),state)
            pd.DataFrame(progress).to_csv(ROOT/"results"/(tag+"_training.csv"),index=False)
            if curves:pd.DataFrame(curves).to_csv(ROOT/"results"/(tag+"_curve.csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--width",type=int,default=32)
    p.add_argument("--interaction",choices=("independent","temporal"),default="independent")
    p.add_argument("--objective",choices=("direct","split","warp","warpfirst","future","blindfuture"),default="direct")
    p.add_argument("--steps",type=int,default=640)
    p.add_argument("--validate",type=int,default=160)
    p.add_argument("--max-unroll",type=int,choices=(1,2,3),default=3)
    p.add_argument("--batch",type=int,default=5)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--architecture",choices=("local","patch","support","issued","decoder","recurrence","resolution","resolutionbag"),default="local")
    p.add_argument("--rate-mode",choices=("none","matched","timing","coupled"),default="none")
    p.add_argument("--phase-pairs",choices=("none","absolute","change"),default="none")
    p.add_argument("--loss-units",choices=("physical","prefix"),default="physical")
    p.add_argument("--variant",default="")
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if args.rate_mode!="none":
        if args.phase_pairs!="none" or args.objective!="direct":
            p.error("source rate resampling requires the unpaired direct physical-velocity objective")
        if not args.variant:args.variant=args.architecture+"rate"+args.rate_mode+args.loss_units
    if args.phase_pairs!="none":
        if args.batch%2 or args.objective!="direct":
            p.error("phase pairs require an even batch and the direct measured-velocity objective")
        if not args.variant:args.variant=args.architecture+"phase"+args.phase_pairs+args.loss_units
    if args.loss_units!="physical" and not args.variant:
        args.variant=args.architecture+"units"
    if args.architecture!="local" and not args.variant:args.variant=args.architecture
    configure("cuda")
    fit(args)
