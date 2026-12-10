"""Compare equally sized probes on directly issued and learned latent features."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file,write
from audit_cold_state import COLD,GEOMETRIES,WIDE,endpoint
from coverage_data import Banks
from fit_coverage import BASE
from fit_isolated_first import SPEC as ISOLATED_SPEC,prior_inputs
from prepare_coverage import ROOT
from ridge_data import SCALE
from run_innovations import read_json
from train_prefix import configure

OUT=ROOT/"cold_readout"
COORDINATES=12
CONDITION=("current","issued_pca","learned_state","time_shifted_state")


def clock(rate):
    j=torch.arange(3,20,2,device="cuda") if rate==1 else torch.arange(1,10,device="cuda")
    return j,(2 if rate==1 else 1)


def patches(t):
    return t.permute(0,2,3,4,1).contiguous().cpu().numpy()


@torch.inference_mode()
def features(model,bank,panel,accept):
    table,raw,archive=panel
    base=[]
    direct=[]
    state=[]
    shifted=[]
    targets=[]
    meta=[]
    for r in (1,2):
        ids=table.index[accept&table.rate.eq(r)].tolist()
        j,k=clock(r)
        for i in range(0,len(ids),8):
            selected=ids[i:i+8]
            q,h,time=(v[selected].cuda() for v in bank["query"][BASE])
            h=h.unsqueeze(2).expand(-1,-1,len(j),-1,-1)
            # The model receives observed features in their original, time-shared layout.
            x=bank["query"][BASE][1][selected].cuda()
            _,z,_,_=model(q,x,time,"parallel")
            nq=q.index_select(2,j)
            v=z.index_select(2,j)
            context=torch.cat((nq,q.index_select(2,j-k),q.index_select(2,(j+k).clamp_max(19)),
                               q.mean(2,True).expand_as(nq),h),dim=1)
            lead=((j+1)*r/20).to(q).view(1,1,-1,1,1).expand(len(q),1,len(j),8,16)
            summary=[nq.square().mean(1,keepdim=True).sqrt(),v.square().mean(1,keepdim=True).sqrt(),lead]
            common=torch.cat((nq,*summary),1)
            e=(raw["y"][selected].cuda()-archive["prior_final"][selected].cuda())/SCALE
            y=F.avg_pool3d(e,(1,4,4)).index_select(2,j)
            meta.extend(table.loc[selected].to_dict("records"))
            for bucket,data in ((base,common),(direct,context),(state,v),(shifted,v.roll(4,2)),(targets,y)):
                bucket.append(patches(data))
    return pd.DataFrame(meta),tuple(np.concatenate(a,axis=0) for a in (base,direct,state,shifted,targets))


def weighted_rows(meta,pixels):
    n=meta.groupby(["domain","rate","file"]).file.transform("size").to_numpy()
    files=meta.groupby(["domain","rate"]).file.transform("nunique").to_numpy()
    w=np.repeat(1/(n*files),pixels)
    return w/w.sum()


def fold_matrices(data):
    meta,tensors=data
    shape=tensors[0].shape
    matrices=tuple(x.reshape(-1,x.shape[-1]).astype(np.float64) for x in tensors)
    w=weighted_rows(meta,np.prod(shape[1:4]))
    return matrices,w,shape


def standard(x,w):
    mu=w@x
    v=((x-mu)**2).T@w
    return mu,np.sqrt(v).clip(min=1e-8)


def regress(training,held):
    (base,view,state,shift,targets),w,_=fold_matrices(training)
    (q,v,z,s,y),_,dims=fold_matrices(held)
    mu,sd=standard(view,w)
    vtr=(view-mu)/sd
    vte=(v-mu)/sd
    _,vector=np.linalg.eigh((vtr*w[:,None]).T@vtr)
    axes=vector[:,-COORDINATES:]
    a=vtr@axes
    b=vte@axes
    labels={"current":(base,q),"issued_pca":(np.column_stack((base,a)),np.column_stack((q,b))),
            "learned_state":(np.column_stack((base,state)),np.column_stack((q,z))),
            "time_shifted_state":(np.column_stack((base,shift)),np.column_stack((q,s)))}
    assert len({d[0].shape[-1] for k,d in labels.items() if k!="current"})==1
    output={}
    for name,(x,obs) in labels.items():
        mu,sd=standard(x,w)
        xb=np.column_stack((np.ones(len(x)),(x-mu)/sd))
        test=np.column_stack((np.ones(len(obs)),(obs-mu)/sd))
        reg=np.eye(xb.shape[-1])*1e-3
        reg[0,0]=0
        weighted=xb*w[:,None]
        coef=np.linalg.solve(weighted.T@xb+reg,weighted.T@targets)
        eps=test@coef-y
        output[name]=(eps**2).reshape(*dims[:4],2).mean(axis=(1,2,3,4))*SCALE**2
    output["frozen_base"]=(y**2).reshape(*dims[:4],2).mean(axis=(1,2,3,4))*SCALE**2
    return output


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    bank=Banks()
    views=prior_inputs(bank,ISOLATED_SPEC)
    data=[]
    stamps={}
    for key in (*GEOMETRIES,"wide"):
        model,stamps[key]=(endpoint(WIDE,"prior_final") if key=="wide" else endpoint(COLD,f"42/{key}/balanced"))
        train=bank.panels["train"]
        held=bank.panels["held"]
        ta=train[0].domain.isin(GEOMETRIES)&train[0].domain.ne(key)
        ha=held[0].domain.isin(GEOMETRIES) if key=="wide" else held[0].domain.eq(key)
        z=features(model,views["train"],train,ta)
        v=features(model,views["held"],held,ha)
        out=regress(z,v)
        keys=["domain","file","origin","member","boundary","rate"]
        q=v[0][keys].copy()
        for name,e in out.items():
            data.append(q.assign(probe=name,fit=key,mse=e))
    all_=pd.concat(data,ignore_index=True)
    all_.to_csv(OUT/"windows.csv",index=False)
    s=all_.groupby(["fit","domain","rate","probe","file"]).mse.mean().groupby(level=[0,1,2,3]).mean().unstack("probe")
    for p in CONDITION:
        s[f"{p}_gain_vs_frozen_pct"]=100*(1-s[p]/s.frozen_base)
    s["latent_gain_vs_issued_pct"]=100*(1-s.learned_state/s.issued_pca)
    s.to_csv(OUT/"summary.csv")
    write(OUT/"receipt.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"COLD_READOUT.md"),models=stamps,
          source=sha_file(ROOT/"coverage_source.json"),physical_grid_shape=[8,16],new_native_denoises=0,
          products={f.name:sha_file(f) for f in OUT.glob("*.csv")}))
    print(s[["current_gain_vs_frozen_pct","issued_pca_gain_vs_frozen_pct","learned_state_gain_vs_frozen_pct",
             "latent_gain_vs_issued_pct"]].to_string(),flush=True)


if __name__=="__main__":
    main()
