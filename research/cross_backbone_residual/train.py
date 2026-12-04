"""Training traces and deployment diagnostics for every fit, including tiny-set fits."""
import time
import numpy as np
import pandas as pd
import torch
from .data import OUT,Bank,configure,write_json
from .models import Direct,ResidualTS
from research.revealed_residual_ts.model import noise_seed

SEEDS=(42,7,109)
SCREEN=("scratch","warm","joint","none","mean","state","increment","separate","lead","attention","mem1","mem2","mem4","mem8")
WEIGHTS=OUT/"weights";TRACES=OUT/"traces"
for folder in (WEIGHTS,TRACES):folder.mkdir(exist_ok=True)

def key(back,kind,seed,tag):
    return f"{back}-{kind}-{seed}-{tag}"

def mk(kind,scale,seed,width,prior=None):
    torch.manual_seed(seed)
    if kind.endswith("ts"):
        return ResidualTS(kind,prior,scale,width).cuda()
    return Direct(kind,scale,seed,width).cuda()

def fast_layout(model):
    for layer in model.modules():
        if isinstance(layer,torch.nn.Conv2d):layer.to(memory_format=torch.channels_last)
        if isinstance(layer,torch.nn.Conv3d):layer.to(memory_format=torch.channels_last_3d)
    return model

def restore(path):
    state=torch.load(path,map_location="cpu")
    old=None
    if state["kind"].endswith("ts"):
        if state["prior_kind"]=="spatial_r":
            from .linear import LinearHead
            old=LinearHead(dict(scale=state["scale"],kind="spatial_r",kernel=3,
                          coef=state["model"]["prior.coefs"],mu=state["model"]["prior.mu"])).cuda()
        else:old=Direct(state["prior_kind"],state["scale"],state["seed"],state["prior_width"]).cuda()
    model=mk(state["kind"],state["scale"],state["seed"],state["width"],old)
    model.omit_history=state["tag"]=="matched_none"
    if state["tag"]=="matched_state":model.direct_state=True
    if state.get("fast",False):fast_layout(model)
    model.serial_draws=not state.get("fast",False)
    model.load_state_dict(state["model"])
    return model.eval()

def random_pair(shape,g):
    return tuple(torch.randn(shape,device="cuda",generator=g) for _ in range(2))

def deployment(model,args,meta,seed,draws=4):
    if not isinstance(model,ResidualTS):return model(*args),None
    h=args[0]
    if getattr(model,"serial_draws",False):
        samples=[]
        for d in range(draws):
            noises=[random_pair((1,*h.shape[1:]),torch.Generator(device="cuda").manual_seed(noise_seed(f,j,d,seed))) for f,j,*_ in meta]
            samples.append(model.draw(*args,tuple(torch.cat(v) for v in zip(*noises))))
        return torch.stack(samples).mean(0),samples[0]
    pairs=[random_pair((1,*h.shape[1:]),torch.Generator(device="cuda").manual_seed(noise_seed(f,j,d,seed)))
           for d in range(draws) for f,j,*_ in meta]
    stack=model.draw(*args,tuple(torch.cat(v) for v in zip(*pairs)),draws=draws)
    stack=stack.reshape(draws,*h.shape)
    return stack.mean(0),stack[0]

@torch.no_grad()
def score(model,bank,indices,seed,noise_diag=False):
    sums=np.zeros(7);levels=[]
    for block in np.array_split(indices,max(1,(len(indices)+23)//24)):
        args=bank.inputs(block,model.depth);h,b,m,mask=args
        y=bank.y[block];r=y-b
        d,one=deployment(model,args,[bank.meta[i] for i in block],seed)
        # Include rounding in the published field for reporting the physical MSE.
        vals=[(y-(b+d)).square().mean(),r.square().mean(),(2*r*d).mean(),d.square().mean(),
              (y-(b+(one if one is not None else d))).square().mean(),r.mean(2).square().mean(),
              (r-d).mean(2).square().mean()]
        sums+=np.array([float(v) for v in vals])*len(block)
        if noise_diag and isinstance(model,ResidualTS):
            g=torch.Generator(device="cuda").manual_seed(9291+int(block[0]))
            nh,nf=random_pair(h.shape,g)
            for t in (.1,.5,1.):
                left,right=model.losses(*args,y,h.new_full((len(h),),t),nh,nf)
                levels.append((len(h),t,float(left),float(right)))
    sums/=len(indices)
    result=dict(zip(("mse","raw","A","Q","mse_single","raw_mean","err_mean"),sums))
    for t in (.1,.5,1.):
        z=[row for row in levels if row[1]==t]
        if z:
            for j,name in [(2,"history"),(3,"future")]:
                result[f"{name}_{t}"]=np.average([v[j] for v in z],weights=[v[0] for v in z])
    return result

def stratified(bank,indices,count):
    return indices[np.linspace(0,len(indices)-1,min(len(indices),count),dtype=int)]

def train(back,kind,seed,tag,fit,val,steps=500,width=32,subset=None,prior=None,tiny=False):
    label=key(back,kind,seed,tag);path=WEIGHTS/(label+".pt")
    curve=TRACES/(label+"-curve.csv");trace=TRACES/(label+"-loss.csv.gz")
    if curve.exists() and trace.exists() and path.exists():return path
    model=mk(kind,fit.scale,seed,width,prior)
    fast=not (tag=="legacy" or tiny)
    if fast:fast_layout(model)
    model.serial_draws=not fast
    model.omit_history=tag=="matched_none"
    if tag=="matched_state":model.direct_state=True
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0007,weight_decay=1e-5)
    rng=np.random.default_rng(seed+101)
    indices=fit.warm if subset is None else np.asarray(subset)
    probe=stratified(fit,indices,96)
    vprobe=val.warm
    checkpoints=sorted({0,25,100,250,steps//2,steps} | {j for j in (500,900,1400,2000) if j<steps})
    best=float("inf");curves=[];losses=[]
    generator=torch.Generator(device="cuda").manual_seed(1007+seed)
    start=time.perf_counter()
    for step in range(steps+1):
        if step in checkpoints:
            model.eval()
            panels=[("fit_probe",fit,probe)]
            if not tiny:panels.append(("validation",val,vprobe))
            if step in (0,steps) and len(indices)>len(probe):panels.append(("fit_full",fit,indices))
            for role,bank,ix in panels:
                result=score(model,bank,ix,seed,noise_diag=True)
                curves.append(dict(step=step,role=role,n=len(ix),seconds=time.perf_counter()-start,**result))
                if role==("fit_probe" if tiny else "validation") and step and result["mse"]<best:
                    best=result["mse"]
                    torch.save(dict(model=model.state_dict(),scale=fit.scale,seed=seed,width=width,step=step,
                        kind=kind,back=back,tag=tag,fast=fast,prior_kind=prior.kind if prior is not None else None,
                        prior_width=getattr(prior,"width",None)),path)
            model.train()
        if step==steps:break
        batch=rng.choice(indices,size=min(12,len(indices)),replace=len(indices)>12)
        args=fit.inputs(batch,model.depth);y=fit.y[batch];h,b,mem,mask=args;r=y-b
        if step==int(.75*steps) and not tiny:
            for group in opt.param_groups:group["lr"]*=.35
        opt.zero_grad(set_to_none=True)
        with torch.backends.cudnn.flags(enabled=True,deterministic=True,allow_tf32=fast):
            if isinstance(model,ResidualTS):
                t=torch.rand(len(h),device="cuda",generator=generator)
                t=torch.where(t>.7,torch.ones_like(t),t/.7)
                left,right=model.losses(*args,y,t,*random_pair(h.shape,generator))
                loss=.5*(left+right);parts=dict(history=float(left),future=float(right))
            else:
                d=model(*args);loss=((d-r)/fit.scale).square().mean()
                parts=dict(batch_mse=float(loss)*fit.scale**2,A=float((2*r*d).mean()),Q=float(d.square().mean()))
            loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        losses.append(dict(step=step+1,loss=float(loss),grad_norm=float(gn),**parts))
    model=restore(path)
    result=score(model,fit,indices,seed,noise_diag=True)
    curves.append(dict(step=torch.load(path,map_location="cpu")["step"],role="selected_fit_full",n=len(indices),
                       seconds=time.perf_counter()-start,**result))
    pd.DataFrame(losses).to_csv(trace,index=False)
    pd.DataFrame(curves).to_csv(curve,index=False)
    print(label,steps,len(indices),"best_positive",best,"time",round(time.perf_counter()-start,1),flush=True)
    return path
