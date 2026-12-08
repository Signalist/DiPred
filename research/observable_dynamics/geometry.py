"""Post-freeze descriptive audit of the remaining error in the selected model."""
import pandas as pd
import torch
from .common import Native,Forecast,OUT,panel,read
from .freeze import verify
from .score import net_for,issue,reserve_block


@torch.inference_mode()
def main():
    ck=verify()
    native=Native();base=Forecast("simple",42,native)
    age=net_for(ck["calibration_pick"],"short",42,native)
    rows=[];gram={}
    for role in ("fit","calibration","test","cylinder","reserve","gap"):
        external=role in ("reserve","gap")
        if external: meta=read(OUT/f"{role}-source.json")
        else: hist,bb,yy,meta=panel(role)
        idx=[i for i in range(len(meta)) if role!="fit" or i%29%4==0]
        for off in range(0,len(idx),8):
            ids=idx[off:off+8];cases=[meta[i] for i in ids]
            if external:
                h=reserve_block(cases,0);b=native(h);y=reserve_block(cases,1)
            else: h,b,y=hist[ids],bb[ids],yy[ids]
            s,_=base.issue(h,b)
            age.reset(h)
            p,_=issue(age,"short",h,b)
            for signal,z in [("R",y-b),("D",s-b),("E",y-s),("after_age",y-p),("age_increment",p-s)]:
                a=z.transpose(1,2).flatten(2).double()
                cov=a@a.mT
                if role=="fit":
                    g=cov.sum(0)
                    gram[signal]=g if signal not in gram else gram[signal]+g
                else:
                    v=torch.linalg.eigh(gram[signal])[1][:,-4:]
                    den=cov.diagonal(dim1=1,dim2=2).sum(1).clamp_min(1e-30)
                    lag=(a[:,1:]*a[:,:-1]).sum((1,2))/(a[:,1:].square().sum((1,2))*a[:,:-1].square().sum((1,2))).sqrt().clamp_min(1e-30)
                    first=torch.linalg.eigvalsh(cov)[:,-1]/den
                    four=(v.T@a).square().sum((1,2))/den
                    mean=20*a.mean(1).square().sum(1)/den
                    for m,l,one,recon,mu in zip(cases,lag.tolist(),first.tolist(),four.tolist(),mean.tolist()):
                        rows.append((role,m["file"],m["start"],signal,l,one,recon,mu))
    pd.DataFrame(rows,columns="role file start signal lag_cosine first_energy fit_four_energy mean_energy".split()).to_csv(OUT/"remaining-structure.csv.gz",index=False)


if __name__=="__main__":main()
