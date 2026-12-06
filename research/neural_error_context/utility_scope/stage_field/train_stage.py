"""Train all five fixed-center arms on the same file-balanced physical windows."""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from stage_data import HERE,TRAIN,VALID,prepare,device,file_hash,AMP
from stage_model import StageField,ARMS,batch
from fit_operating import KEYS,STRATUM,meta as registered_meta,sampling


def join(roles,roles_data):
    index=registered_meta(roles,{r:roles_data[r][0] for r in roles})
    common=("history_issue","issue","hist","memory","scale","y")
    addition=("patch","stage","center")
    data={k:torch.cat([roles_data[r][n][k] for r in roles]).cuda()
          for n,keys in enumerate((common,addition)) for k in keys}
    return data,index


def skill(m,base,rows):
    tab=rows.assign(pred=m,base=base).groupby(STRATUM+["file"])[["pred","base"]].mean()
    ratio=tab.groupby(level=[0,1,2]).mean()
    return float(np.log(ratio.pred/ratio.base).mean())


@torch.inference_mode()
def validate(model, data, rows, base, count):
    model.eval()
    mse=[]
    for j in range(0,len(rows),count):
        inp,y=batch(data,slice(j,j+count),model.arm)
        with torch.autocast(device_type="cuda",dtype=AMP):
            p=model(*inp)
        mse.append((p-y).square().mean((1,2,3,4)))
    out=torch.cat(mse).cpu().numpy()
    return skill(out,base,rows),out


def train(arms,seed,steps,batch_size,loader=prepare,output=HERE):
    device()
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    roles=TRAIN+VALID
    output.mkdir(exist_ok=True,parents=True)
    data={r:loader(r) for r in roles}
    tr,fit=join(TRAIN,data)
    va,valid=join(VALID,data)
    del data
    assert not set(zip(fit.domain,fit.file)) & set(zip(valid.domain,valid.file))
    baseline=lambda d:(d["center"]-d["y"]).square().mean((1,2,3,4)).cpu().numpy()
    prob,scale=sampling(fit,baseline(tr))
    scale=torch.as_tensor(scale,device="cuda",dtype=torch.float32)
    base=baseline(va)
    print("source",len(fit),len(valid),torch.cuda.memory_allocated(),flush=True)
    for arm in arms:
        rng=np.random.default_rng(seed)
        torch.manual_seed(seed)
        model=StageField(arm).cuda()
        optim=torch.optim.AdamW(model.parameters(),lr=.001)
        scaler=torch.cuda.amp.GradScaler(init_scale=4096,growth_interval=5000)
        started=time.time()
        name=f"{arm}_{seed}_{steps}"
        log=[]
        best=float("inf")
        first_adapter_step=None
        for step in range(steps+1):
            row=dict(step=step)
            if step%150==0 or step==steps:
                val,pred=validate(model,va,valid,base,batch_size)
                if step==0:
                    assert np.array_equal(pred,base)
                row["criterion"]=val
                if val<best:
                    best=val
                    dest=output/f"{name}.pt"
                    torch.save(dict(weight=model.state_dict(),arm=arm,seed=seed,budget=steps,step=step,
                                    validation=val,amp="float16"),dest)
                    valid[KEYS].assign(mse=pred,center=base).to_csv(output/f"{name}_windows.csv.gz",index=False)
                    checkpoint=dict(step=step,criterion=val,sha=file_hash(dest))
                print(name,step,val,round(time.time()-started,2),flush=True)
            if step<steps:
                model.train()
                ids=rng.choice(len(fit),size=batch_size,replace=True,p=prob)
                inp,y=batch(tr,ids,arm)
                with torch.autocast(device_type="cuda",dtype=AMP):
                    p,low,detail,hidden,weights=model(*inp,details=True)
                err=(p-y).square()
                loss=(err.mean((1,2,3,4))/scale[ids]).mean()
                optim.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                grad=float(model.adapter.stem[0].weight.grad.norm())
                fgrad=float(model.core.memory.proxy[0].weight.grad.norm())
                if first_adapter_step is None and grad>0:
                    first_adapter_step=step
                if step==5:
                    assert first_adapter_step is not None and fgrad>0,(grad,fgrad)
                size=float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.))
                optim.param_groups[0]["lr"] = .001 if step<2*steps/3 else .00025
                old=scaler.get_scale()
                scaler.step(optim)
                scaler.update()
                if scaler.get_scale()<old:
                    raise FloatingPointError((arm,"AMP update skipped",step))
                vals=[err.mean(),loss,err[:,:,:1].mean(),err[:,:,:5].mean(),err[:,:,-5:].mean(),
                      (low+detail).square().mean(),low.square().mean(),detail.square().mean(),
                      hidden.float().var(unbiased=False),*weights.unbind()]
                keys=["mse","normalized_loss","first","early5","late5","correction_energy","coarse_energy",
                      "local_energy","state_variance","slot_0","slot_1","slot_2"]
                row.update(zip(keys,torch.stack(vals).tolist()))
                row.update(grad=size,adapter_grad=grad,history_memory_grad=fgrad)
            log.append(row)
        pd.DataFrame(log).to_csv(output/f"{name}_training.csv",index=False)
        rec=dict(arm=arm,seed=seed,budget=steps,batch=batch_size,windows=len(fit),validation=len(valid),
                 files=valid[["domain","file"]].drop_duplicates().shape[0],
                 params=sum(t.numel() for t in model.parameters()),selected=checkpoint,time=time.time()-started,
                 first_adapter_grad_step=first_adapter_step,amp_scale=4096,
                 code={p:file_hash(HERE/p) for p in ("stage_data.py","stage_model.py","train_stage.py")},
                 roles={r:file_hash(HERE/f"{r}_identity.json") for r in roles},
                 center={r:file_hash(output/f"{r}_center_identity.json") for r in roles}
                 if output!=HERE else "H-only 42 / 1800")
        (output/f"{name}_identity.json").write_text(json.dumps(rec,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=900)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    train(a.arms,a.seed,a.steps,a.batch)
