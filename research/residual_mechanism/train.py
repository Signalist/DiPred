import json
import time
import numpy as np
import pandas as pd
import torch
from research.residual_20to20.data import digest
from .common import HERE,OUT,CFG,base_model,forecast,panel,configure,write_json
from .model import Mechanism

C=json.loads((HERE/"training.json").read_text())
WORK=HERE.parents[1]/".cache/residual-mechanism"
WORK.mkdir(exist_ok=True,parents=True)


def inputs(seed):
    spec=base_model(seed)
    values=[]
    for role in ("fit","selection"):
        h,b,y,_=panel(role)
        f=forecast(spec,h,b)
        values.append((h,b,f,y))
    return values,spec[2],spec[3]


def run(kind,seed,budget,panels,mu,sd):
    best_path=OUT/f"{kind}-{seed}.pt"
    resume=WORK/f"{kind}-{seed}.pt"
    torch.manual_seed(seed)
    net=Mechanism(kind).cuda()
    net.local.to(memory_format=torch.channels_last_3d)
    net.out.to(memory_format=torch.channels_last_3d)
    h,b,f,y=panels[0]
    hv,bv,fv,yv=panels[1]
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    best=(fv-yv).square().mean().item()
    track=[dict(step=0,mse=best)]
    start=0
    if resume.exists():
        state=torch.load(resume,map_location="cuda")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        best,track,start=state["best"],state["trace"],state["step"]
        if start>=budget:
            return min(row["mse"] for row in track if 0<row["step"]<=budget)
    else:
        torch.save(dict(kind=kind,model=net.state_dict(),step=0),best_path)
    ids=np.random.default_rng(seed+181).integers(len(f),size=(C["full_steps"],C["batch"]))
    tic=time.monotonic()
    for j in range(start,budget):
        i=ids[j]
        for g in opt.param_groups:
            g["lr"]=.001 if j<450 else .0004 if j<1200 else .0002
        d,m=net(h[i],b[i],f[i],mu,sd)
        loss=((d+m-(y[i]-f[i]))/.02).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if (j+1)%C["validation_interval"]==0:
            with torch.no_grad():
                d,m=net(hv,bv,fv,mu,sd)
                mse=(fv+d+m-yv).square().mean().item()
                q=(d+m).square().mean().item()
            track.append(dict(step=j+1,mse=mse,Q=q,train_batch_loss=loss.item()))
            if mse < best:
                best=mse
                torch.save(dict(kind=kind,model=net.state_dict(),step=j+1),best_path)
    torch.save(dict(kind=kind,net=net.state_dict(),opt=opt.state_dict(),best=best,trace=track,step=budget),resume)
    torch.save(dict(kind=kind,model=net.state_dict(),step=budget),OUT/f"last-{kind}-{seed}.pt")
    pd.DataFrame(track).to_csv(OUT/f"trace-{kind}-{seed}.csv",index=False)
    print(seed,kind,budget,"best",best,"last",mse,"seconds",round(time.monotonic()-tic,1),flush=True)
    return min(v["mse"] for v in track[1:])


def main():
    configure()
    panels,mu,sd=inputs(42)
    scores={k:run(k,42,C["pilot_steps"],panels,mu,sd) for k in C["pilot"]}
    family=min(("time","transport"),key=scores.get)
    kinds=C["family_controls"][family]
    native_mse=float((panels[1][2]-panels[1][3]).square().mean())
    budget=C["full_steps"] if scores[family]<.99*native_mse else 1200
    write_json(OUT/"pilot.json",dict(family=family,nonzero=scores,formal=kinds,budget=budget))
    for seed in CFG["seeds"]:
        if seed!=42:
            del panels
            panels,mu,sd=inputs(seed)
        for k in kinds:
            run(k,seed,budget,panels,mu,sd)
    files={p.name:digest(p) for p in OUT.glob("*.pt")}
    write_json(OUT/"lock.json",dict(family=family,formal=kinds,budget=budget,seeds=CFG["seeds"],weights=files,
               protocols={k:digest(HERE/k) for k in ("protocol.json","training.json","model.py","train.py")}))
    print("locked",family,kinds)


if __name__=="__main__":
    main()
