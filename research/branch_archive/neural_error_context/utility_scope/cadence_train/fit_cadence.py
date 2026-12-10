"""Fit equal-capacity velocity corrections with matched sample and risk controls."""
import argparse
from collections import defaultdict
import json
import time

import numpy as np
import pandas as pd
import torch

from cadence_data import HERE,AMP,prepare,device,file_hash
from stage_model import StageField

FIT=("sim_fit","fit","train")
VALID=("sim_validation","source_selection","valid")
ARMS=("erm","paired","window","shuffled","agreement","history")
IDS=["role","domain","file","member","origin","rate"]
REGIMES=["role","domain","rate"]
KEYS=("hist","support","issue","history_issue","center","scale","y")
COEFFICIENT=.5


def files(pack):
    """All exact paired-source frames are hashed at issue; older fixtures retain source lineage."""
    return pack["frame_index"]


def lineage(packs):
    # Preserve evaluation first when any complete velocity frame repeats across folds.
    named={}
    for role,part in packs.items():
        named[role]=files(part)
    source=defaultdict(set)
    exclude=set()
    reports=[]
    for role in ("sim_validation","sim_fit"):
        for k,frames in sorted(named[role].items()):
            hits=defaultdict(int)
            for s in frames:
                for old in source[s]:
                    hits[old]+=1
            bad=[(a,b,n) for (a,b),n in sorted(hits.items()) if n>=5]
            if bad:
                exclude.add((role,k))
            else:
                for f in frames:
                    source[f].add((role,k))
            reports.append(dict(role=role,file=k,distinct_frames=len(frames),included=not bad,physical_overlap=bad))
    data=dict(files=reports,rule="All paired frames pooled by source trajectory; five or more exact complete velocity frames excludes alias. Validation priority. Previously established source lineage also applies.")
    (HERE/"pair_lineage.json").write_text(json.dumps(data,indent=2)+"\n")
    return exclude


def stack(packs,roles,exclude,cuda=True):
    ids=[]
    buf=[]
    for role in roles:
        d=packs[role]
        meta=pd.DataFrame(d["meta"])
        mask=np.asarray([(r.role,r.domain+"/"+r.file) not in exclude for r in meta.itertuples()],dtype=bool)
        ids.append(meta.loc[mask])
        buf.append({k:d[k][mask] for k in KEYS})
    frames=pd.concat(ids,ignore_index=True)
    columns=frames[["domain","file","role"]].drop_duplicates()
    assert not columns.duplicated(["domain","file"]).any()
    values={k:torch.cat([b[k] for b in buf]) for k in KEYS}
    if cuda:
        values={k:a.cuda() for k,a in values.items()}
    return values,frames


def batching(data,ids,arm):
    names=("hist","support","history_issue" if arm=="history" else "issue","center","scale")
    h,s,q,H,scale=[data[key][ids].cuda(non_blocking=True).float() for key in names]
    return (h,s,q,H,scale,None),data["y"][ids].cuda(non_blocking=True).float()


def fixed_scale(tr,rows,va):
    m=(tr["center"]-tr["y"]).square().mean((1,2,3,4)).cpu().numpy()
    group=rows.assign(baseline=m).groupby(["domain","rate","file"]).baseline.mean().groupby(level=[0,1]).mean()
    def apply(r):
        val=np.array([group.loc[a,b] for a,b in zip(r.domain,r.rate)],dtype=np.float32)
        assert (val>0).all() and np.isfinite(val).all()
        return torch.as_tensor(val,device="cuda")
    return apply(rows),apply(va)


class Sampler:
    def __init__(self,table,seed):
        self.gen=np.random.default_rng(seed)
        numeric=table[table.role.eq("sim_fit")]
        self.pool={}
        for domain,x in numeric.groupby("domain"):
            cases={}
            for name,rows in x.groupby("file"):
                pairs=[]
                for end,r in rows.groupby("boundary"):
                    r=r.sort_values("rate")
                    assert r.rate.tolist()==[1,2]
                    pairs.append(r.index.to_numpy())
                cases[name]=np.stack(pairs)
            self.pool[domain]=cases
        self.domains=list(self.pool)
        other=table[~table.role.eq("sim_fit")]
        groups=other.groupby("domain").file.transform("nunique")
        repeated=other.groupby(["domain","file"]).file.transform("size")
        w=(1./groups/repeated).to_numpy()
        self.other=other.index.to_numpy()
        self.prob=w/w.sum()

    def draw(self):
        geo=self.gen.choice(self.domains)
        source=self.pool[geo]
        same=self.gen.choice(list(source),3,replace=False)
        pair=np.stack([source[f][self.gen.integers(len(source[f]))] for f in same]).ravel()
        tail=self.gen.choice(self.other,6,p=self.prob,replace=True)
        return np.concatenate((pair,tail))


def aggregate(meta,score,baseline):
    table=meta.assign(mse=score,center=baseline).groupby(REGIMES+["file"])[["mse","center"]].mean()
    final=table.groupby(level=[0,1,2]).mean()
    return float(np.log(final.mse/final.center).mean())


def penalty(excess,arm):
    pair=excess[:6].reshape(3,2)
    if arm=="window":
        return pair.clamp_min(0).mean()
    if arm=="shuffled":
        pair=torch.stack((pair[:,0],pair[:,1].roll(1)),1)
    if arm in ("paired","shuffled"):
        return pair.amax(1).clamp_min(0).mean()
    return excess.new_zeros(())


@torch.inference_mode()
def evaluate(model,data,meta,arm,base):
    model.eval()
    out=[]
    for i in range(0,len(meta),12):
        x,y=batching(data,slice(i,i+12),arm)
        with torch.autocast(device_type="cuda",dtype=AMP):
            forecast=model(*x)
        out.append((forecast-y).square().mean((1,2,3,4)))
    score=torch.cat(out).cpu().numpy()
    return aggregate(meta,score,base),score


def run(arms,seed,steps):
    device()
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    packs={r:prepare(r) for r in FIT+VALID}
    exclude=lineage(packs)
    train,meta=stack(packs,FIT,exclude)
    val,vm=stack(packs,VALID,exclude)
    assert not set(zip(meta.domain,meta.file))&set(zip(vm.domain,vm.file))
    ref,validref=fixed_scale(train,meta,vm)
    vm[IDS].assign(fit_normalizer=validref.cpu().numpy()).to_csv(HERE/"validation_scope.csv.gz",index=False)
    meta[IDS].assign(fit_normalizer=ref.cpu().numpy()).to_csv(HERE/"training_scope.csv.gz",index=False)
    del packs
    base=(val["center"]-val["y"]).square().mean((1,2,3,4)).cpu().numpy()
    print("samples",len(meta),len(vm),"files",vm[["domain","file"]].drop_duplicates().shape[0],flush=True)
    for arm in arms:
        torch.manual_seed(seed)
        selector=Sampler(meta,seed)
        model=StageField("history" if arm=="history" else "final").cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        scaler=torch.cuda.amp.GradScaler(init_scale=4096,growth_interval=5000)
        best=float("inf")
        records=[]
        name=f"{arm}_{seed}_{steps}"
        start=time.time()
        for step in range(steps+1):
            entry=dict(step=step)
            if step%150==0 or step==steps:
                val_score,mse=evaluate(model,val,vm,arm,base)
                if step==0:
                    assert np.array_equal(mse,base)
                entry["validation"]=val_score
                if val_score<best:
                    best=val_score
                    p=HERE/f"{name}.pt"
                    torch.save(dict(weights=model.state_dict(),arm=arm,seed=seed,budget=steps,step=step,
                                    objective=COEFFICIENT,validation=val_score),p)
                    vm[IDS].assign(mse=mse,center=base).to_csv(HERE/f"{name}_windows.csv.gz",index=False)
                    selected=dict(step=step,score=val_score,sha=file_hash(p))
                print(name,step,val_score,round(time.time()-start,1),flush=True)
            if step<steps:
                model.train()
                ids=selector.draw()
                x,y=batching(train,ids,arm)
                with torch.autocast(device_type="cuda",dtype=AMP):
                    p,l,d,state,attn=model(*x,details=True)
                err=(p-y).square()
                plain=err.mean((1,2,3,4))/ref[ids]
                hist=(x[3]-y).square().mean((1,2,3,4))/ref[ids]
                if arm=="agreement":
                    same1=p[:6:2,:,1::2]
                    same2=p[1:6:2,:,:10]
                    if step==0:
                        assert torch.equal(y[:6:2,:,1::2],y[1:6:2,:,:10])
                    units=(ref[ids[:6:2]]*ref[ids[1:6:2]]).sqrt()
                    surcharge=((same1-same2).square().mean((1,2,3,4))/units).mean()
                else:
                    surcharge=penalty(plain-hist,arm)
                loss=plain.mean()+COEFFICIENT*surcharge
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),2))
                opt.param_groups[0]["lr"]=.001 if step<2*steps/3 else .00025
                old=scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                assert scaler.get_scale()>=old,(arm,"step overflow",step)
                nums=[loss,plain.mean(),surcharge,err.mean(),err[:,:,:1].mean(),err[:,:,:5].mean(),err[:,:,-5:].mean(),
                      (p-x[3]).square().mean(),state.float().var(unbiased=False),
                      (plain[:6]-hist[:6]).reshape(3,2).amax(1).clamp_min(0).mean()]
                entry.update(zip(("loss","ordinary_loss","penalty","physical_mse","first","early5","late5",
                                  "correction_energy","state_variance","paired_harm"),torch.stack(nums).tolist()))
                entry["grad"]=grad
                entry["adapter_grad"]=float(model.adapter.stem[0].weight.grad.norm())
                entry["context_grad"]=float(model.core.memory.proxy[0].weight.grad.norm())
            records.append(entry)
        raw=pd.DataFrame(records)
        assert raw.loc[1:8,"adapter_grad"].max()>0 and raw.loc[1:8,"context_grad"].max()>0
        raw.to_csv(HERE/f"{name}_training.csv",index=False)
        manifest=dict(arm=arm,seed=seed,budget=steps,pair_coefficient=COEFFICIENT,train=len(meta),valid=len(vm),
                      params=sum(p.numel() for p in model.parameters()),selected=selected,
                      scope={r:file_hash(HERE/f"{r}_identity.json") for r in FIT+VALID},
                      data_lineage=file_hash(HERE/"pair_lineage.json"),code=file_hash(HERE/"fit_cadence.py"))
        (HERE/f"{name}_identity.json").write_text(json.dumps(manifest,indent=2)+"\n")

if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    q.add_argument("--seed",type=int,default=42)
    q.add_argument("--steps",type=int,default=900)
    a=q.parse_args()
    run(a.arms,a.seed,a.steps)
