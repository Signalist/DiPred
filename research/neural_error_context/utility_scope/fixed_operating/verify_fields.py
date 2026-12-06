"""Rebuild the emitted dense fields and save fluctuation and alignment metrics."""
import json
import numpy as np
import pandas as pd
import torch

from operating_data import HERE,VALID,ARMS,Components,stream,bundle,device,power,dynamic
from fit_operating import KEYS,STRATUM
from ridge_boundary import ROOT,RidgeParts,ARMS as RIDGE_ARMS,ReadoutTwo
from state_data import file_hash

def data_row(meta,arm,p,y,center):
    err=p-y
    d=p-center
    v,t=dynamic(p),dynamic(y)
    q,s=power(v),power(t)
    dot=(v*t).flatten(1).mean(1)
    stat=torch.stack((power(err),q,s,dot/(q*s).clamp_min(1e-28).sqrt(),power(d),
                      ((y-center)*d).flatten(1).mean(1)),1).cpu().numpy()
    columns=["mse","fluctuation","target_fluctuation","fluct_corr","energy","dot"]
    meta=pd.DataFrame(meta)
    return meta.assign(arm=arm,**{c:stat[:,i] for i,c in enumerate(columns)})

def save(output,table):
    if "member" not in table:
        table["member"]=0
    table["member"]=table.member.fillna(0).astype(int)
    plus=KEYS+["arm"]
    current=pd.read_csv(output/"physical_leads.csv.gz",low_memory=False)
    mean=current.groupby(plus,as_index=False).mse.mean()
    synced=table.merge(mean,on=plus,validate="one_to_one")
    assert len(synced)==len(table)
    assert np.allclose(synced.mse_x,synced.mse_y,atol=8e-9,rtol=6e-5)
    table.to_csv(output/"issued_windows.csv.gz",index=False)
    names=["mse","fluctuation","target_fluctuation","fluct_corr","energy","dot"]
    table.groupby(STRATUM+["file","arm"])[names].mean().groupby(level=STRATUM+["arm"]).mean().to_csv(output/"issued_domains.csv")
    print(output.name,len(synced),float((synced.mse_x-synced.mse_y).abs().max()),flush=True)

@torch.inference_mode()
def run():
    device()
    primary=Components(diagnostics=True)
    ridge=RidgeParts()
    folds=[]
    for arm in RIDGE_ARMS:
        p=torch.load(ROOT/f"{arm}_42_900.pt",map_location="cpu")
        net=ReadoutTwo(arm).cuda().eval()
        net.load_state_dict(p["model"])
        folds.append((net,p["mean"].cuda(),p["std"].cuda()))
    coef=pd.read_csv(HERE/"source_coefficients.csv.gz").pivot(index=KEYS,columns="arm",values="coefficient")
    tables=[];later=[]
    for role in VALID:
        data=bundle(role)
        xx,z,yy=data["data"]
        i=0
        for raw,rows in stream(role):
            for j in range(0,len(rows),8):
                rr=rows[j:j+8]
                q=slice(i+j,i+j+len(rr))
                p=slice(j,j+len(rr))
                x,fields,b,v,y=[f.cuda() for f in (xx[q],z[q],raw["b"][p],raw["v"][p],yy[q])]
                assert torch.equal(x.cpu(),raw["x"][p])
                table=pd.DataFrame(rr).assign(role=role)
                if "member" not in table:table["member"]=0
                t=coef.loc[pd.MultiIndex.from_frame(table[KEYS])]
                h,ds,*_=primary.causal(x,fields,b)
                local,rd,fe,_=ridge.causal_parts(x,fields,b)
                plain=dict(native=b, strong_direct=v, history_center=h, ridge=local, logit=primary.mix["logit"].from_fields(x,fields))
                for name,v in plain.items():
                    tables.append(data_row(table,name,v,y,h))
                    later.append(data_row(table,name,v,y,local))
                for arm in t:
                    alternative=ds["history" if arm in ("history","constant_history") else "native"]
                    coeff=torch.as_tensor(t[arm].to_numpy(),device="cuda",dtype=x.dtype)
                    forecast=h+coeff[:,None,None,None,None]*alternative
                    tables.append(data_row(table,arm,forecast,y,h))
                for j0,(arm,(n,mu,sd)) in enumerate(zip(RIDGE_ARMS,folds)):
                    c=n(((fe[:,j0]-mu)/sd).clamp(-8,8))
                    s,d=rd["history" if arm=="split_history" else "native"]
                    pred=local+c[:,0,None,None,None,None]*s+c[:,1,None,None,None,None]*d
                    later.append(data_row(table,arm,pred,y,local))
            i+=len(rows)
        assert i==len(data["rows"])
    save(HERE,pd.concat(tables,ignore_index=True))
    save(ROOT,pd.concat(later,ignore_index=True))
    ids={p.name:file_hash(p) for p in (HERE/"fit_identity.json",ROOT/"fit_identity.json")}
    (HERE/"verification_identity.json").write_text(json.dumps(dict(fits=ids,code=file_hash(HERE/"verify_fields.py")),indent=2)+"\n")

if __name__=="__main__":
    run()
