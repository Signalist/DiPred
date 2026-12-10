"""Decode frozen recurrent features against the newest true strong-point residual."""
import csv
from types import SimpleNamespace

import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from acquire_poitiers import sha_file,write
from cf_archive import canonical
from fit_cylinder_state import features,schedule
from freeze_states import RAW,RECEIPT,ROOT,read
from history_basis import native_defaults
from issue_centres import observed
from observed_attention import rows as measure
from ridge_data import FOLDS,SCALE,fold_arrays
from sampling_context.score_context import boot,gain
from score_external import GZIP,METRICS
from score_frozen import valid
from spectral_phase_data import load as panels
from state_interventions import capture,feed_once
from train_prefix import configure

OUT=ROOT/"readout"
ARMS=("recurrent","reset","displaced","direct")
STEPS=(80,160)
SEED=42
MAIN="strong_point"


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.point=nn.Conv3d(8,12,3,padding=1)
        self.old=nn.Conv3d(36,12,3,padding=1)
        self.merge=nn.Conv3d(24,12,3,padding=1)
        self.out=nn.Conv3d(12,2,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,x,stage,state,side):
        q=F.silu(self.point(x))
        z=F.silu(self.old(torch.cat((stage,state,side),1)))
        d=self.out(F.silu(self.merge(torch.cat((q,z),1))))*SCALE
        return (d-d.mean(2,keepdim=True)).repeat_interleave(2,-1).repeat_interleave(2,-2),z


def volume(a):
    return F.avg_pool3d(a,(1,2,2))


@torch.no_grad()
def inputs(p,bank,table,base):
    m,_=canonical("support",SEED)
    raw={k:v.cuda() for k,v in bank.items()}
    h,q=features(raw,table,RAW)
    observed,local,recurrent,reset=[],[],[],[]
    for i in range(0,len(h),4):
        z=capture(m,h[i:i+4],q[i:i+4])
        init=z.initial[:,:,None].expand_as(z.previous)
        no_state=feed_once(m,init,z.query)
        observed.append(z.observed)
        local.append(z.local)
        recurrent.append(z.state)
        reset.append(no_state)
    obs,features_at,with_state,without_state=(torch.cat(x) for x in (observed,local,recurrent,reset))
    status=dict(recurrent=with_state,reset=without_state,displaced=with_state.roll((4,8),(-2,-1)),
                direct=features_at)
    delta=base-p.x[:,:,-1:]
    motion=p.x[:,:,-1:]-p.x[:,:,-5:-4]
    gap=p.native-base
    q=torch.cat((delta,gap,base-torch.cat((p.x[:,:,-1:],base[:,:,:-1]),2),motion.expand_as(base)),1)
    return (volume(q)/SCALE).asinh(),features_at,obs.unsqueeze(2).expand_as(features_at),status


def run(train,valid,inputs_,a,base,y,order,filename):
    torch.manual_seed(SEED)
    net=Readout().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=1e-4)
    all_x,local,obs,state=inputs_
    data=(all_x,local,state[a],obs)
    track=[]
    output={}
    for j,ids in enumerate(order,1):
        i=[train[k] for k in ids]
        d,z=net(*[v[i] for v in data])
        e=((base[i]+d-y[i])/SCALE).square()
        loss=e.mean()
        if j==1:
            assert not d.count_nonzero()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        g=net.old.weight.grad.norm()
        if j==2:
            assert g>0
        optimizer.step()
        track.append([float(v) for v in (j,loss,e[:,:,:1].mean(),e[:,:,:5].mean(),e[:,:,-5:].mean(),
                                          grad,g,z.var(),d.square().mean())])
        if j in STEPS:
            with torch.no_grad():
                output[j]=(base[valid]+net(*[v[valid] for v in data])[0]).cpu()
            torch.save(net.state_dict(),OUT/f"{filename}_{j}.pt")
    with (OUT/f"{filename}_training.csv").open("w") as f:
        wr=csv.writer(f)
        wr.writerow(("step","scaled_mse","first","early5","late5","gradient","old_feature_gradient","state_var","increment_energy"))
        wr.writerows(track)
    return output


def score(t):
    log=[]
    for (domain,k,rate),s in pd.concat((t,t.assign(rate=0))).groupby(["modality","checkpoint","rate"]):
        for name in METRICS:
            x=s.groupby(["group","file","arm"])[name].mean().unstack()
            assert len(x)==16
            for ref in (MAIN,"reset","displaced","direct","native","simple_refit","ordinary_ridge","full"):
                if ref in x.columns:
                    log.append(dict(domain=domain,checkpoint=k,rate=rate,metric=name,reference=ref,**boot(x[["recurrent",ref]],gain)))
    y=pd.DataFrame(log)
    y.to_csv(OUT/"paired.csv",index=False)
    print(y.query("rate==0 & metric in ['mse','dynamic'] & reference in ['strong_point','reset','displaced','direct']")[
          ["domain","checkpoint","metric","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def main():
    configure()
    native_defaults()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    archive,proof=panels()
    a=[]
    for domain,p in archive.items():
        packet=read(domain)
        valid(p,packet)
        table=pd.DataFrame(packet["rows"])
        source,path=observed(domain)
        base=source["pred"][str(SEED)]["full"].cuda() if domain=="numerical" else p.base
        z=inputs(p,packet["bank"],table,base)
        for fold,g in enumerate(FOLDS):
            i,j=fold_arrays(packet["rows"],g)
            order=schedule(table.iloc[i].reset_index(drop=True),SEED,STEPS[-1])
            found={u:run(i,j,z,u,base,p.target,order,f"{domain}_{fold}_{u}") for u in ARMS}
            labels=[p.rows[k] for k in j]
            y=p.target[j].cpu()
            meta=SimpleNamespace(target=y,rows=labels,mask=torch.ones_like(y[:,0],dtype=torch.bool))
            for k in STEPS:
                preds={r:p.refs[r][j] for r in ("native","simple_refit","full","strong_direct","ordinary_ridge")}
                preds[MAIN]=base[j].cpu()
                preds.update({arm:p[k] for arm,p in found.items()})
                a.extend(dict(v,modality=domain,fold=fold,boundary=labels[l//20%len(j)]["boundary"])
                         for l,v in enumerate(measure(meta,preds,SEED,k)))
            print(domain,fold,"trained",flush=True)
    q=pd.DataFrame(a)
    assert q.groupby(["modality","file","origin","rate","arm","checkpoint"]).lead.nunique().eq(20).all()
    q=q.assign(first=q.mse.where(q.lead.eq(1)),early5=q.mse.where(q.lead.le(5)),late5=q.mse.where(q.lead.ge(16)))
    q.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    score(q)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),registration=sha_file(ROOT/"READOUT.md"),issue=sha_file(RECEIPT),
          models=len(archive)*len(FOLDS)*len(ARMS),parameters=sum(p.numel() for p in Readout().parameters()),
          train_steps=list(STEPS),seed=SEED,rows=len(q),targets=proof,new_native_denoises=0,
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
