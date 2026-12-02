"""Fit the original Simple head and matched physical-time operators on their own rollouts."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from research.corrector_simple_baseline.model import network
from .data import Episodes, ROOT, groups
from .full_residual import draw
from .full_residual_train import atomic_save, random_batch
from .simple_res_comparison import ARCHIVE, load_original, read

TAG = "simple_res_dynamics"
ARMS = ("simple", "difference", "recurrent", "instant")
STEPS = 480
BATCH = 4
SCALE = read(ARCHIVE / "config.json")["physical_residual_rms"]


def apply_state(raw, gates, state, action):
    forget, drive, cross, release = gates.chunk(4, 1)
    retain = forget.sigmoid()
    inputs = (1 - retain) * (drive.tanh()*raw + cross.tanh()*raw.flip((1,)))
    if action == "instant":
        return raw + release.tanh()*inputs, None
    if action == "reset_window":
        state = None
    # Inclusive scan of affine recurrences m[t] = retain[t]*m[t-1] + inputs[t].
    # Composition preserves the order of physical frames and their individual gates.
    a, b = retain, inputs
    offset = 1
    while offset < raw.shape[2]:
        b = torch.cat((b[:,:,:offset], b[:,:,offset:] + a[:,:,offset:]*b[:,:,:-offset]), 2)
        a = torch.cat((a[:,:,:offset], a[:,:,offset:]*a[:,:,:-offset]), 2)
        offset *= 2
    memory = b if state is None else b + a * state
    return raw + release.tanh()*memory, memory[:,:,-1:]


def issue(model, native, history, arm, state=None, action=None):
    point = draw(native, history)
    if arm == "no_corrector":
        return point, None
    h, p = ((v-native.mean)/native.std for v in (history, point))
    if arm in ("simple", "difference"):
        correction = model(h, p)
    else:
        z = torch.cat((h,p), 1).contiguous(memory_format=torch.channels_last_3d)
        hidden = model.net[2](model.net[1](model.net[0](z)))
        raw = model.net[4](model.net[3](hidden))
        correction, state = apply_state(raw, hidden, state, action or arm)
    return (point + SCALE * correction).contiguous(), state


def initial(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if seed == 42:
        return load_original(read(ARCHIVE/"FROZEN.json")["checkpoints"]["native"], "cuda")
    return network("cuda")


def paths(arm, seed):
    stem = f"{TAG}_{arm}_{seed}"
    return (ROOT/"weights"/(stem+".pt"), ROOT/"weights"/(stem+"_resume.pt"),
            ROOT/"results"/(stem+"_curve.csv"))


def batch_plan(ds, seed):
    rng = np.random.default_rng(seed)
    plan = []
    for step in range(1,STEPS+1):
        rows = random_batch(ds, rng, BATCH)
        unroll = 1 if step <= STEPS//8 else 2
        burn = 0 if step <= STEPS//8 else int(rng.integers(0, 3 if step<=STEPS//3 else 9))
        plan.append((rows,burn,unroll))
    return plan


@torch.inference_mode()
def validate(model, native, dev, arm):
    values = []
    for rows in groups(dev.cases(200,"dev"),4):
        seq = dev.load(rows,200)
        h, state = seq[:,:,:20].contiguous(), None
        for j in range(10):
            h, state = issue(model, native, h, arm, state)
            err = h-seq[:,:,20*(j+1):20*(j+2)]
            metrics = torch.stack((err.square().mean((1,2,3,4)),err.mean(2).square().mean((1,2,3))),1)
            values.extend((r["file"],r["re"],j,float(m),float(dc)) for r,(m,dc) in zip(rows,metrics.cpu().tolist()))
    df=pd.DataFrame(values,columns=["file","re","j","mse","dc"])
    def macro(q):
        return q.groupby(["re","file"])[["mse","dc"]].mean().groupby("re").mean().mean()
    main = macro(df[df.j>0])
    return dict(primary=main.mse, wave=main.mse-main.dc, first=macro(df[df.j==0]).mse,
                late=macro(df[df.j>=8]).mse)


def fit(train, dev, native, plan, arm, seed):
    dst, resume, curve_path = paths(arm,seed)
    schedule_items = [[[(r["file"],r["start"]) for r in rows],burn,unroll] for rows,burn,unroll in plan]
    cfg = dict(seed=seed, arm=arm, updates=STEPS, batch=BATCH, physical_scale=SCALE,
               backbone=sha(CHECKPOINT), source_code=sha(Path(__file__)),
               schedule_sha256=hashlib.sha256(json.dumps(schedule_items).encode()).hexdigest())
    net = initial(seed)
    assert sum(p.numel() for p in net.parameters()) == 3042
    optim = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim,STEPS,eta_min=.00002)
    first, best, calls, seconds = 0, float("inf"), 0, 0.
    curves, losses = [], []
    if resume.exists():
        ck = torch.load(resume,map_location="cpu")
        assert ck["config"]==cfg
        net.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"]); torch.cuda.set_rng_state_all(ck["cuda_rng"])
        first,best,calls,seconds = ck["step"],ck["best"],ck["training_denoiser_samples"],ck["train_seconds"]
        curves = ck["curves"]
        if first==STEPS:
            assert dst.is_file() and curve_path.is_file()
            return
    start = perf_counter()
    for step in range(first+1,STEPS+1):
        rows,burn,unroll = plan[step-1]
        seq = train.load(rows,20*(burn+unroll))
        h, state = seq[:,:,:20].contiguous(), None
        with torch.no_grad():
            for _ in range(burn):
                h,state = issue(net,native,h,arm,state)
        optim.zero_grad(set_to_none=True)
        loss = 0.
        for k in range(unroll):
            h,state = issue(net,native,h,arm,state)
            t=20*(1+burn+k)
            error = (h-seq[:,:,t:t+20])/SCALE
            term = error.square().mean()
            if arm=="difference":
                term = term + .5*error.diff(dim=2).square().mean()
            loss = loss + term/unroll
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optim.step(); sched.step()
        losses.append((float(loss.detach()),float(grad)))
        calls += 4*BATCH*(burn+unroll)
        if step % (STEPS//3) == 0:
            seconds += perf_counter()-start
            stats = validate(net.eval(),native,dev,arm)
            loss_mean, grad_mean = np.mean(losses,axis=0)
            curves.append(dict(step=step,train_loss=loss_mean,grad_norm=grad_mean,
                               training_denoiser_samples=calls,train_seconds=seconds,**stats))
            losses.clear()
            if stats["primary"] < best:
                best=stats["primary"]
                atomic_save(dict(config=cfg,model=net.state_dict(),step=step,validation=stats),dst)
            pd.DataFrame(curves).to_csv(curve_path,index=False)
            atomic_save(dict(config=cfg,model=net.state_dict(),optimizer=optim.state_dict(),scheduler=sched.state_dict(),
                             curves=curves,step=step,best=best,training_denoiser_samples=calls,train_seconds=seconds,
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),resume)
            print(seed,arm,step,stats["primary"],flush=True)
            start=perf_counter()
            net.train()


def audit(native, x):
    torch.manual_seed(52)
    fields = torch.randn(2,2,20,5,7,device="cuda",dtype=torch.float64)
    gates = torch.randn(2,8,20,5,7,device="cuda",dtype=torch.float64)
    state = torch.randn_like(fields[:,:,:1])
    actual,end = apply_state(fields,gates,state,"recurrent")
    ref=[]
    mem=state
    f,b,c,g = gates.chunk(4,1)
    for t in range(20):
        sl=slice(t,t+1)
        u=fields[:,:,sl]
        a=f[:,:,sl].sigmoid()
        mem=a*mem+(1-a)*(b[:,:,sl].tanh()*u+c[:,:,sl].tanh()*u.flip((1,)))
        ref.append(u+g[:,:,sl].tanh()*mem)
    discrepancy=float((torch.cat(ref,2)-actual).abs().max())
    assert discrepancy<1e-12 and (end-mem).abs().max()<1e-12
    model=initial(42)
    with torch.no_grad():
        p=native(x)
        for arm in ARMS:
            q,_=issue(model,native,x,arm)
            assert torch.equal(q,p)
        model.net[-1].weight.normal_(std=.01)
    first,s=issue(model,native,x,"recurrent")
    second,_=issue(model,native,first,"recurrent",s)
    gh,gs=torch.autograd.grad(second.square().mean(),(first,s))
    assert gh.norm()>0 and gs.norm()>0 and all(not p.requires_grad for p in native.net.parameters())
    return dict(scan_max_abs=discrepancy,zero_start_matches_native=True,
                second_window_to_first_grad=float(gh.norm()), second_window_to_memory_grad=float(gs.norm()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,7])
    opts=p.parse_args()
    native=Native()
    train,dev=(Episodes("dipred",role) for role in ("fit","dev"))
    sample=dev.load(dev.cases(200,"dev")[:1],20)[:,:,:20].contiguous()
    checks=audit(native,sample)
    (ROOT/"results"/(TAG+"_audit.json")).write_text(json.dumps(checks,indent=2)+"\n")
    for seed in opts.seeds:
        plan=batch_plan(train,seed)
        for arm in opts.arms:
            fit(train,dev,native,plan,arm,seed)
