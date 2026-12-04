"""Single-arm timings, excluding backbone and storage, using a complete source validation file."""
import json
import time
import torch
import pandas as pd
from .common import OUT,get_model,package,configure,design,columns,moments,indices,scale_step,fit

def clock():
    torch.cuda.synchronize()
    return time.perf_counter()

def main():
    m=get_model("dipred");lock=json.loads((OUT/"lock-dipred.json").read_text())
    lam=lock["ridge"];alpha=m["w"].new_tensor(lock["alpha"]["query"])
    _,h,b,p,y=next(package("dipred","val"));e=y-p
    costs=[]
    for name in ["source_fixed","single","joint_recent","prefix_all","query_trained","site_field","site_field_map"]:
        grams=[];sw=torch.zeros_like(m["w"]);field_sum=torch.zeros_like(columns(e[:1])[0],dtype=torch.float64)
        eye=torch.eye(84,device=sw.device,dtype=sw.dtype)
        site=m["w"].new_tensor(json.loads((OUT/"site-lock.json").read_text())["alpha"])
        for j in range(1,len(h)):
            t=clock()
            if name.startswith("site_field"):
                d=field_sum/(10+len(grams))
                if name=="site_field_map":d=d@site
                u=clock()
                forecast=p[j]+d.reshape(32,64,2,20).permute(2,3,0,1).float()
                end=clock()
                field_sum+=columns(e[j:j+1])[0].double()
                grams.append(None)
            else:
                w=sw if name=="single" else torch.zeros_like(sw)
                k=lock["meta_arm"] if name=="query_trained" else name
                if grams and k in ("prefix_all","joint_recent"):
                    ix=indices(k,len(grams))
                    w=fit(torch.stack([grams[i] for i in ix]).mean(0),lam)
                    if name=="query_trained":w=scale_step(w,alpha)
                u=clock()
                x=design(m,h[j:j+1],b[j:j+1],p[j:j+1],e[j-1:j])[0]
                d=x@(m["w"]+w)
                forecast=p[j]+d.reshape(32,64,2,20).permute(2,3,0,1).float()
                end=clock()
                if name!="source_fixed":
                    g=moments(x,columns(e[j:j+1])[0].double(),m["w"])
                    grams.append(g)
                    if name=="single":
                        sw+=.1*torch.linalg.solve(g[:84,:84]+eye,g[:84,84:]-g[:84,:84]@sw)
            after=clock()
            if j>1:costs.append(dict(arm=name,window=j+1,pre_issue_fit_ms=(u-t)*1000,
                issue_ms=(end-u)*1000,reveal_ms=(after-end)*1000))
    d=pd.DataFrame(costs);d.to_csv(OUT/"cost.csv",index=False)
    print(d.groupby("arm")[["pre_issue_fit_ms","issue_ms","reveal_ms"]].median().round(3).to_string())

if __name__=="__main__":
    configure()
    with torch.inference_mode():main()
