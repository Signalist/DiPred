"""Compare open, corrected-block and corrected-frame paths using physical identities."""
import argparse
import time
import numpy as np
import pandas as pd
import torch
from research.structured_residual.core import Native
from research.dy_residual.data import digest,read_json,save_json
from .train import CFG,DEVICE,HERE,OUT,model,setup,sync
from .long_data import LONG,load
from .long_train import rollout as blocks
from .frame import FRAME,FrameCorrector,raw_block,rollout as frames
from .score import Writer,metric


def specification(mode):
    receipt={}
    conf=LONG if mode=="long" else FRAME
    arms=([p+"_"+n for p in ("open","closed") for n in LONG["trained"]] if mode=="long" else FRAME["models"])
    for seed in CFG["seeds"]:
        folder=OUT/mode/str(seed)
        r=read_json(folder/"training.json")
        assert set(r["methods"])==set(arms)
        for arm in arms:
            info=r["methods"][arm]
            names=[("",info.get("sha256",info.get("selected_sha256")))]
            if mode=="long":
                names.append(("-final",info["final_sha256"]))
            for suffix,hashed in names:
                p=folder/(arm+suffix+".pt")
                assert digest(p)==hashed
                receipt[str(p.relative_to(OUT))]=hashed
    return dict(protocol=digest(HERE/(mode+"_protocol.json")),weights=receipt,short_freeze=digest(OUT/"freeze.json"),
                code={name:digest(HERE/name) for name in ("long_score.py","long_train.py","frame.py","long_data.py","model.py")},
                training_cache={r:digest(OUT/f"{mode}-{r}-cache.json") for r in ("fit","selection")})


def variants(mode):
    if mode=="frame":
        return [(kind,kind,path) for kind in FRAME["models"] for path in ("open","closed")]
    trained=[(train+"_"+kind,kind,path) for kind in LONG["trained"] for train,path in
             (("open","open"),("open","closed"),("closed","closed"),("closed","open"))]
    transfers=[("short_"+kind,kind,path) for kind in LONG["transfer"] for path in ("open","closed")]
    fixed=[("closed_"+kind+"-final",kind,"closed") for kind in ("SimpleRes-physical","Tangent-physical")]
    return trained+transfers+fixed


def measured(before, update):
    # Preserve failure in the complete cohort. One invalid pixel invalidates that window/lead.
    valid=(before.isfinite() & update.isfinite()).all(-1).all(-1).all(1)
    safe=valid[:,None,:,None,None]
    a=torch.where(safe,before,0.)
    d=torch.where(safe,update,0.)
    values=metric(a,d)
    missing=~valid[:,None,:].expand_as(a[:,:,:,0,0]).cpu().numpy()
    values[missing]=[np.nan,np.inf,np.nan,np.nan]
    return values


@torch.no_grad()
def score(mode,role):
    assert specification(mode)==read_json(OUT/(mode+"-freeze.json"))
    (h,b,y),cases=load(role)
    ref=raw_block(role) if mode=="frame" else b
    native=Native(device=DEVICE)
    folder=OUT/mode
    raw_writer=Writer(folder/f"{role}-raw.csv.gz")
    stages=Writer(folder/f"{role}-flow.csv.gz")
    for i in range(0,len(cases),12):
        s=slice(i,i+12)
        err=y[s].double()-ref[s].double()
        raw_writer.add("Native",0,cases[s],metric(err,torch.zeros_like(err)))
    costs=[]
    failures=[]
    for seed in CFG["seeds"]:
        for source,kind,path in variants(mode):
            if mode=="frame":
                net=FrameCorrector(kind,native.mean,native.std).to(DEVICE)
                weights=folder/str(seed)/(source+".pt")
            else:
                net=model(kind.split("-")[0])
                weights=(OUT/"cross"/str(seed)/(kind+".pt") if source.startswith("short_") else
                         folder/str(seed)/(source+".pt"))
            net.load_state_dict(torch.load(weights,map_location=DEVICE))
            net.eval()
            arm=source+"@"+path
            ticks=0.
            calls=native.calls
            for i in range(0,len(cases),12):
                s=slice(i,i+12)
                a,bb,rr,yy=(v[s].to(DEVICE) for v in (h,b,ref,y))
                sync()
                tick=time.perf_counter()
                if mode=="long":
                    raw,z=blocks(native,net,a,bb,path)
                elif path=="closed":
                    raw,z=frames(native,net,a,bb[:,:,0])
                else:
                    raw=rr
                    out=torch.cat([v+net(v) for v in raw.transpose(1,2).flatten(0,1).split(128)])
                    z=out.reshape(len(a),200,2,32,64).transpose(1,2)
                sync()
                ticks+=time.perf_counter()-tick
                e=yy.double()-rr.double()
                raw,z,rr=raw.double(),z.double(),rr.double()
                vals=measured(e,z-rr)
                valid=z.isfinite().all(-1).all(-1).all(1).cpu().numpy()
                for row,mask in zip(cases[s],valid):
                    damaged=np.flatnonzero(~mask)
                    failures.append(dict(file=row["file"],start=row["start"],arm=arm,seed=seed,
                        first_invalid=int(damaged[0]+1) if damaged.size else 0,finite_leads=int(mask.sum())))
                raw_writer.add(arm,seed,cases[s],vals)
                if path=="closed":
                    inherited=measured(e,raw-rr)
                    immediate=measured(yy.double()-raw,z-raw)
                    valid_pair=np.isfinite(immediate).all(-1)&np.isfinite(inherited).all(-1)&np.isfinite(vals).all(-1)
                    total=(vals[...,0]-vals[...,1])[valid_pair]
                    via=(inherited[...,0][valid_pair]-inherited[...,1][valid_pair]
                         +immediate[...,0][valid_pair]-immediate[...,1][valid_pair])
                    precision=2e-12*(np.abs(immediate[...,0][valid_pair])+np.abs(vals[...,1][valid_pair]))+2e-15
                    assert (np.abs(total-via)<=precision).all()
                    stages.add(arm+"/inherited",seed,cases[s],inherited)
                    stages.add(arm+"/immediate",seed,cases[s],immediate)
            costs.append(dict(role=role,seed=seed,arm=arm,seconds=ticks,windows=len(h),extra_native_batches=native.calls-calls))
        print("scored",mode,role,seed,flush=True)
    raw_writer.close()
    stages.close()
    pd.DataFrame(failures).to_csv(folder/(role+"-stability.csv"),index=False)
    pd.DataFrame(costs).to_csv(folder/(role+"-cost.csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["long","frame"])
    p.add_argument("action",choices=["freeze","score"])
    p.add_argument("roles",nargs="*")
    args=p.parse_args()
    setup()
    if args.action=="freeze":
        lock=specification(args.mode)
        path=OUT/(args.mode+"-freeze.json")
        if path.exists():
            assert read_json(path)==lock
        else:
            save_json(path,lock)
        print("locked",args.mode,len(lock["weights"]),"weights",flush=True)
    else:
        for role in args.roles:
            score(args.mode,role)
