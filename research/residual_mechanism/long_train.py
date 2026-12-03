"""On-policy 200-frame training and the identical-budget raw-rollout control."""
import argparse
import hashlib
import time
import numpy as np
import torch
from .long_data import LONG,load
from .train import CFG,DEVICE,OUT,model,setup,sync
from research.structured_residual.core import Native
from research.dy_residual.data import normalization,digest,save_json


@torch.no_grad()
def rollout(native,net,h,base,path):
    # The only observed input is h. The prefix forecast is shared exactly across all arms.
    ctx=h
    raws,issued=[],[]
    for j,block in enumerate(base.split(20,2)):
        raw=block if j==0 or path=="open" else native(ctx)
        prediction=raw+net(ctx,raw)
        raws.append(raw)
        issued.append(prediction)
        ctx=prediction if path=="closed" else raw
    return torch.cat(raws,2),torch.cat(issued,2)


@torch.no_grad()
def valid(native,net,block,path):
    total=0.
    for h,b,y in zip(*(x.split(4) for x in block)):
        _,z=rollout(native,net,h,b,path)
        total+=(y.double()-z.double()).square().mean().item()*len(h)
    return total/len(block[0])


def train(seed, resume=False):
    native=Native(device=DEVICE)
    blocks=[]
    for role in ("fit","selection"):
        (h,b,y),cases=load(role)
        blocks.append(tuple(v.to(DEVICE) for v in (h,b,y)))
    h,b,y=blocks[0]
    _,std=normalization(h,y)
    rng=np.random.default_rng(seed)
    seq=rng.integers(len(h),size=(LONG["steps"]//10,LONG["batch"]))
    folder=OUT/"long"/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    receipt=dict(seed=seed,stream_sha256=hashlib.sha256(seq.tobytes()).hexdigest(),std=std.flatten().tolist(),methods={})
    if resume and (folder/"training.json").exists():
        import json
        saved=json.loads((folder/"training.json").read_text())
        assert saved["stream_sha256"]==receipt["stream_sha256"] and saved["seed"]==seed
        for key,value in saved["methods"].items():
            assert digest(folder/(key+".pt"))==value["selected_sha256"]
            assert digest(folder/(key+"-final.pt"))==value["final_sha256"]
        receipt=saved
    # Fixed fit probe uses both origins of every fifth training trajectory.
    sample=torch.arange(0,len(h),10,device=DEVICE)
    fit_probe=tuple(v[sample] for v in (h,b,y))
    for path in ("open","closed"):
        for name in LONG["trained"]:
            kind,loss=name.split("-")
            arm=path+"_"+name
            if arm in receipt["methods"]:
                continue
            torch.manual_seed(seed)
            net=model(kind)
            opt=torch.optim.AdamW(net.parameters(),lr=CFG["lr"],weight_decay=CFG["weight_decay"])
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,LONG["steps"],eta_min=CFG["end_lr"])
            best=float("inf")
            history=[dict(step=0,selection=(blocks[1][1]-blocks[1][2]).double().square().mean().item(),
                          fit_probe=(fit_probe[1]-fit_probe[2]).double().square().mean().item())]
            seconds=0.
            calls=0
            j=0
            for ids in seq:
                ctx=h[ids]
                for k in range(10):
                    j+=1
                    start=20*k
                    sync()
                    tick=time.perf_counter()
                    if k==0 or path=="open":
                        raw=b[ids,:,start:start+20]
                    else:
                        raw=native(ctx)
                        calls+=1
                    delta=net(ctx,raw)
                    issued=raw+delta
                    error=issued-y[ids,:,start:start+20]
                    if loss=="standard":
                        error=error*(std.min()/std)
                    opt.zero_grad(set_to_none=True)
                    (error/CFG["unit"]).square().mean().backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),CFG["grad_clip"])
                    opt.step()
                    sched.step()
                    ctx=(issued if path=="closed" else raw).detach()
                    sync()
                    seconds+=time.perf_counter()-tick
                    if j in LONG["candidates"]:
                        m=valid(native,net,blocks[1],path)
                        probe=valid(native,net,fit_probe,path)
                        history.append(dict(step=j,selection=m if np.isfinite(m) else None,
                                            fit_probe=probe if np.isfinite(probe) else None,
                                            selection_finite=bool(np.isfinite(m)),fit_probe_finite=bool(np.isfinite(probe))))
                        if m<best:
                            step,best=j,m
                            torch.save(net.state_dict(),folder/(arm+".pt"))
            torch.save(net.state_dict(),folder/(arm+"-final.pt"))
            receipt["methods"][arm]=dict(selected=step,mse=best,seconds=seconds,steps=j,windows=j*len(seq[0]),
                        full_episodes=len(seq)*len(seq[0]),extra_training_backbone_batches=calls,
                        history=history,selected_sha256=digest(folder/(arm+".pt")),final_sha256=digest(folder/(arm+"-final.pt")))
            save_json(folder/"training.json",receipt)
            print("long",seed,arm,step,best,"training_seconds",round(seconds,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int,choices=CFG["seeds"])
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    setup()
    train(args.seed,args.resume)
