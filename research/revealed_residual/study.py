import sys,time,hashlib
import numpy as np
import pandas as pd
import torch
from .data import HERE,OUT,CACHE,CFG,DEVICE,rows,load,setup,sync,read_json,save_json,digest
from .model import ARMS
from .stream import Stream,state_hash
from research.residual_mechanism.panels import array_hash


def moments(r,d):
    r,d=r.double(),d.double()
    vals=torch.stack([r.square().mean((-1,-2)),(r-d).square().mean((-1,-2)),
                      2*(r*d).mean((-1,-2)),d.square().mean((-1,-2))],-1)
    return vals.squeeze(0).cpu().numpy()


def run(role,arm,seed,steps=0,lr=0.,limit=None,count=None,tag=None,shuffle=False,freeze_i=False):
    stream=Stream(arm,seed,steps,lr,freeze_i)
    measures=[];history=[];files=[]
    cohort=rows(role)[:count]
    diag=None
    if shuffle:
        assert role=="selection"
        diag=[load(r) for r in cohort]
    started=time.perf_counter()
    for i,row in enumerate(cohort):
        x,b=load(row) if diag is None else diag[i]
        stream.reset()
        n=len(b) if limit is None else min(limit,len(b))
        if tag:
            folder=CACHE/"issued"/tag/str(seed)
            folder.mkdir(exist_ok=True,parents=True)
            # Ordered, exact float32 [round, (delta, issued), channel, lead, y, x].
            path=folder/(row["file"]+".bin")
            archive=path.open("wb")
        file_scores=[]
        for k in range(n):
            meta=row["issues"][k]
            h=x[k:k+1].to(DEVICE);base=b[k:k+1].to(DEVICE)
            if shuffle and k:
                other,other_b=diag[(i+1)%len(diag)]
                old_h,old_b,_,origin=stream.mem
                stream.mem=(old_h,old_b,(other[k:k+1]-other_b[k-1:k]).to(DEVICE),origin)
            before=stream.updates
            identity=state_hash(stream.net) if tag else None
            sync();tic=time.perf_counter()
            delta,issued=stream.predict(h,base)
            sync();pred_ms=1000*(time.perf_counter()-tic)
            if tag:
                a,z=delta.cpu(),issued.cpu()
                for v in (a,z):
                    archive.write(v.contiguous().numpy().tobytes())
                archive.flush()
                assert array_hash(h.cpu())==meta["h"] and array_hash(base.cpu())==meta["b"]
                event=dict(file=row["file"],group=row["group"],k=k,seed=seed,arm=tag,
                           h=meta["h"],b=meta["b"],c=array_hash(a),issued=array_hash(z),state=identity,
                           memory_source=k-1 if k else -1,valid=int(k>0),updates_at_issue=before)
            # Scorer alone receives y after all 20 issued frames are archived.
            y=x[k+1:k+2].to(DEVICE)
            scores=moments(y.double()-base.double(),delta)
            exact=(y.double()-issued.double()).square().mean((-1,-2))[0].cpu().numpy()
            np.testing.assert_allclose(scores[:,:,1],exact,atol=4e-10,rtol=5e-5)
            scores[:,:,1]=exact
            file_scores.append(scores)
            sync();tic=time.perf_counter()
            stream.reveal(y)
            sync();update_ms=1000*(time.perf_counter()-tic)
            if tag:
                history.append(dict(**event,updates_after=stream.updates,predict_ms=pred_ms,reveal_ms=update_ms,
                                    reveal=meta["y"],issue_time=meta["issue_time"],reveal_time=meta["reveal_time"]))
        measures.append(np.stack(file_scores))
        files.append(row["file"])
        if tag:
            archive.close()
    if tag:
        dest=OUT/role/tag
        dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/(str(seed)+".npz"),**dict(zip(files,measures)))
        pd.DataFrame(history).to_csv(dest/(str(seed)+"-events.csv.gz"),index=False)
    return dict(role=role,arm=arm,seed=seed,steps=steps,lr=lr,files=len(files),
                windows=sum(map(len,measures)),mse=np.mean([v[:,:,:,1].mean() for v in measures]),seconds=time.perf_counter()-started)


def pilot():
    logs=[run("selection",arm,42,limit=8,count=2) for arm in ("Native","Simple-M0","Simple-M1","DY-M0","DY-M1")]
    pd.DataFrame(logs).to_csv(OUT/"pilot.csv",index=False)
    print(pd.DataFrame(logs).to_string(index=False),flush=True)


def tune():
    logs=[]
    for steps in CFG["online_steps"]:
        for lr in CFG["online_lr"]:
            for arm in ("Simple-M1","DY-M1"):
                row=run("selection",arm,42,steps,lr)
                logs.append(row);print(row,flush=True)
    df=pd.DataFrame(logs)
    df.to_csv(OUT/"tuning.csv",index=False)
    best=df.groupby(["steps","lr"],as_index=False).mse.mean().sort_values(["mse","steps","lr"]).iloc[0]
    save_json(OUT/"choice.json",dict(steps=int(best.steps),lr=float(best.lr)))


def manifest():
    return dict(config=digest(HERE/"protocol.json"),code={p:digest(HERE/p) for p in ("stream.py","model.py","study.py","train.py","data.py")},
                source={r:digest(OUT/(r+"-cache.json")) for r in ("fit","selection")},
                training={str(seed)+"/"+a:digest(OUT/str(seed)/(a+".json")) for seed in CFG["seeds"] for a in ARMS},
                choice=read_json(OUT/"choice.json"),tuning=digest(OUT/"tuning.csv"),
                checkpoints={str(seed)+"/"+a:digest(OUT/str(seed)/(a+".pt")) for seed in CFG["seeds"] for a in ARMS})


def validate_freeze():
    assert manifest()==read_json(OUT/"freeze.json")


def evaluate(role):
    validate_freeze()
    choice=read_json(OUT/"choice.json")
    logs=[]
    for seed in CFG["seeds"]:
        for arm in ("Native",)+ARMS:
            if arm=="Native" and seed!=42:
                continue
            adapt=[False,True] if arm in ARMS[:4] else [arm in ("IF-single-M1","SimpleWide-M1")]
            for on in adapt:
                tag=arm+"A"+str(int(on)) if arm!="Native" else "Native-refresh"
                result=run(role,arm,seed,choice["steps"] if on else 0,choice["lr"],tag=tag)
                logs.append(dict(tag=tag,**result));print(role,seed,tag,result["mse"],flush=True)
        if role=="selection":
            for arm in ("Simple-M1","DY-M1"):
                logs.append(run(role,arm,seed,tag=arm+"-permuted",shuffle=True))
            logs.append(run(role,"DY-M1",seed,**choice,tag="DY-M1-Fonly",freeze_i=True))
        pd.DataFrame(logs).to_csv(OUT/(role+"-runs.csv"),index=False)


if __name__=="__main__":
    setup()
    action=sys.argv[1]
    if action=="pilot":pilot()
    elif action=="tune":tune()
    elif action=="freeze":
        if (OUT/"freeze.json").exists():validate_freeze()
        else:save_json(OUT/"freeze.json",manifest())
    else:evaluate(action)
