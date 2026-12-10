"""Directional supervision in material coordinates without changing inference."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from analyze_alignment import paired, render
from fit_material import ANCHOR, HISTORY, LABELS, METRICS, banks, inputs, model_from, output, set_device
from fit_modal import schedule
from kinematics_data import digest
from material import Innovation, pack_history
from physical_metrics import rows

HERE=Path(__file__).resolve().parent
SPECS={"moving_supervised":("native_material","forward"),
       "fixed_supervised":("native_material","fixed"),
       "reversed_supervised":("native_material","reverse"),
       "parallel_supervised":("native_parallel","forward"),
       "history_supervised":("history_material","forward")}
COMPS=("native",ANCHOR,"prior_final",HISTORY,"ordinary_logit","empirical","fforma6")
CHECKS=(360,720)


def changes(e,geo,orientation):
    before,after=e[:,:,:-1],e[:,:,1:]
    if orientation=="fixed":
        return after-before
    n,c,t,h,w=before.shape
    v=geo.movedim(1,-1)*e.new_tensor([2/(w-1),2/(h-1)])
    row,col=torch.meshgrid(torch.linspace(-1,1,h,device=e.device),torch.linspace(-1,1,w,device=e.device),indexing="ij")
    grid=torch.stack((col,row),dim=-1)[None]
    grid=grid-v if orientation=="forward" else grid+v
    frames=before.transpose(1,2).reshape(n*t,c,h,w)
    pull=F.grid_sample(frames,grid.repeat_interleave(t,0),mode="bilinear",padding_mode="border",align_corners=True)
    return after-pull.unflatten(0,(n,t)).transpose(1,2)


@torch.no_grad()
def scales(p,index):
    values={"fixed":[],"forward":[],"reverse":[]}
    for i in range(0,len(index),20):
        ix=slice(i,min(i+20,len(index)))
        e=p[ANCHOR][ix]-p["y"][ix]
        _,geo,_=pack_history(p["x"][ix],p["support"][ix])
        for k in values:
            values[k].append(changes(e,geo,k).square().mean((1,2,3,4)).cpu().numpy())
    out={}
    for k,v in values.items():
        means=index.assign(e=np.concatenate(v)).groupby(["domain","file"]).e.mean()
        out[k]=means.groupby(level=0).mean().clip(lower=1e-9).to_dict()
    return out


def fit(name,mode,orientation,root,pools,tabs,draws,mses,shapes):
    torch.manual_seed(42)
    model=Innovation().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0005)
    trace=[]
    stamps=hashlib.sha256()
    snapshots={}
    units=[[torch.tensor([scale[d] for d in table.domain],device="cuda",dtype=torch.float32)
            for table in tabs] for scale in (mses,shapes)]
    for step,ids in enumerate(draws,1):
        all_f=[torch.cat(it) for it in zip(*(inputs(p,j,mode) for p,j in zip(pools,ids)))]
        s,y=[torch.cat([p[k][j] for p,j in zip(pools,ids)]) for k in (ANCHOR,"y")]
        u,v=[torch.cat([x[j] for x,j in zip(pair,ids)]) for pair in units]
        for one in ids:
            stamps.update(one.astype(np.int64).tobytes())
        d,state,force=output(model,all_f,mode)
        if step==1:
            assert torch.equal(s,s+d)
        residual=s+d-y
        actual=residual.square().mean((1,2,3,4))
        shifted=changes(residual,all_f[2],orientation).square().mean((1,2,3,4))
        base=(actual/u).mean()
        aux=(shifted/v).mean()
        loss=base+.5*aux
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        fd=float(model.state.weight.grad.norm())
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        optimizer.step()
        values=(step,float(actual.detach().mean()),float(shifted.detach().mean()),float(base.detach()),
                float(aux.detach()),float(loss.detach()),float(grad),fd)
        assert np.isfinite(values).all()
        if step==3:
            assert fd>0
        trace.append(values)
        if step in CHECKS:
            f=root/f"{name}_{step}.pt"
            torch.save(model.state_dict(),f)
            snapshots[str(step)]=digest(f)
            print(name,step,round(float(actual.detach().mean()),9),flush=True)
    pd.DataFrame(trace,columns=("step","physical_mse","physical_increment_error","primary","aux","loss","grad",
                                "recurrent_grad")).to_csv(root/f"{name}_training.csv",index=False)
    return dict(variant=mode,orientation=orientation,weights=snapshots,source_batches=stamps.hexdigest(),
                params=sum(v.numel() for v in model.parameters()),updates=len(draws))


@torch.inference_mode()
def score(root,dev,indices,receipts):
    reference=HERE.parent/"replication/42"
    receipt=json.loads((reference/"receipt.json").read_text())
    proof={}
    output_rows=[]
    for step in CHECKS:
        for name,old in (("native_mse", "native_material"),("parallel_mse","native_parallel"),
                         ("history_mse","history_material")):
            file=reference/f"{old}_{step}.pt"
            assert digest(file)==receipt["training"][old]["weights"][str(step)]
            proof[f"{name}/{step}"]=digest(file)
        byvar={k:(SPECS[k][0],model_from(root/f"{k}_{step}.pt")) for k in SPECS}
        for name,old in (("native_mse","native_material"),("parallel_mse","native_parallel"),
                         ("history_mse","history_material")):
            byvar[name]=(old,model_from(reference/f"{old}_{step}.pt"))
        for data,index in zip(dev,indices):
            for a in range(0,len(index),12):
                ix=np.arange(a,min(a+12,len(index)))
                target,anchor=data["y"][ix],data[ANCHOR][ix]
                record=index.iloc[ix].to_dict("records")
                for ref in COMPS:
                    output_rows.extend(dict(v,checkpoint=step) for v in rows(record,ref,data[ref][ix],target,anchor))
                for k,(mode,model) in byvar.items():
                    if k in receipts:
                        assert receipts[k]["weights"][str(step)]==digest(root/f"{k}_{step}.pt")
                    d,*_=output(model,inputs(data,ix,mode),mode)
                    output_rows.extend(dict(v,checkpoint=step) for v in rows(record,k,anchor+d,target,anchor))
    return pd.DataFrame(output_rows),proof


def export(frame,root):
    frame.to_csv(root/"physical_leads.csv.gz",index=False)
    group=["panel","checkpoint","domain","stratum","file","role","rate","arm"]
    keys=[*group,"member","origin"]
    s=frame.assign(first=frame.mse.where(frame.lead.eq(1)),early5=frame.mse.where(frame.lead.le(5)),
                   late5=frame.mse.where(frame.lead.ge(16)))
    one=s.groupby(keys)[list(METRICS)].mean().groupby(level=group)[list(METRICS)].mean().reset_index()
    one.to_csv(root/"files.csv.gz",index=False)
    summaries=[]
    for names,table in one.groupby(group[:4]):
        arm="moving_supervised"
        for ref in sorted(set(table.arm)-{arm}):
            p=table[table.arm.isin((arm,ref))]
            for metric in ("mse","dynamic","lag1","lag4","first","early5","late5"):
                r=paired(p,metric,"arm",arm,ref)
                if r:
                    summaries.append(dict(zip(group[:4],names),arm=arm,reference=ref,metric=metric,**r))
    pd.DataFrame(summaries).to_csv(root/"paired.csv",index=False)
    cases=frame[frame.checkpoint.eq(720)].groupby(
        ["panel","domain","stratum","file","rate","arm","lead"]).mse.mean()
    curve=cases.groupby(level=["panel","domain","stratum","file","arm","lead"]).mean().groupby(
        level=["panel","domain","stratum","arm","lead"]).mean().reset_index()
    curve.to_csv(root/"curves.csv",index=False)
    names=dict(LABELS,moving_supervised="Observed moving loss",fixed_supervised="Fixed grid loss",
               reversed_supervised="Opposite moving loss",native_mse="Original moving model",
               parallel_supervised="Parallel moving loss",history_supervised="History moving loss")
    for key,v in curve.groupby(["panel","domain","stratum"]):
        p=v.pivot(index="lead",columns="arm",values="mse")
        keep=("native",ANCHOR,"prior_final","native_mse",*SPECS)
        render(p,{n:names[n] for n in keep},root/("_".join(key)))


def main():
    set_device()
    root=HERE/"screen42"
    root.mkdir(exist_ok=True)
    pools,tables,sources=banks()
    recorded=json.loads((HERE.parent/"replication/42/receipt.json").read_text())
    assert sources==recorded["upstream"]
    base=recorded["fixed_training_mse_scale"]
    aux=scales(pools[0],tables[0])
    draws=schedule(tables[0],tables[1],720,42)
    receipts={}
    for name,(mode,kind) in SPECS.items():
        run=fit(name,mode,kind,root,pools[:2],tables[:2],draws,base,aux[kind])
        assert run["source_batches"]==recorded["training"][mode]["identical_blocks_sha"]
        receipts[name]=run
    frame,proof=score(root,pools[2:],tables[2:],receipts)
    export(frame,root)
    evidence=dict(code=digest(Path(__file__)),supplied_training_scales=base,aux_scales=aux,aux_multiplier=.5,
                  models=receipts,baseline_controls=proof,sources=sources,registered_records=len(frame),
                  ics_used=False,confirmation_used=False,seed=42,development_raw_windows=414,extra_native_calls=0)
    (root/"receipt.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print("Scored",len(frame),"real physical lead results with derivative objective.")


if __name__=="__main__":
    main()
