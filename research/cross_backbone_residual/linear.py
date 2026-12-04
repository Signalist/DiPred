"""Exactly fitted supervised 1x1 time-mixing heads. No hand-set correction coefficients."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from .data import ARMS,OUT,Bank,configure,digest,write_json

FOLDER=OUT/"linear-weights"
FOLDER.mkdir(exist_ok=True)

def features(h,b,m,scale,mu):
    last=h[:,:,-1:]
    components=[torch.ones_like(last[:,0]),((last-mu)/scale).squeeze(2),
                ((h[:,:,:-1]-last)/scale).flatten(1,2),((b-last)/scale).flatten(1,2),m[:,0].flatten(1,2)/scale]
    return torch.cat(components,1)

class LinearHead(nn.Module):
    depth=1
    def __init__(self,ck):
        super().__init__()
        self.scale=ck["scale"];self.kind=ck["kind"];self.kernel=ck.get("kernel",1)
        self.register_buffer("mu",ck["mu"])
        from .data import BB
        self.register_buffer("sd",torch.load(BB/"normalization.pt")["std"],persistent=False)
        self.register_buffer("coefs",ck["coef"])
    def forward(self,h,b,m,mask):
        x=features(h,b,m,self.scale,self.mu)
        if self.kernel==3:
            channels=(len(self.coefs)-1)//9
            weights=self.coefs[1:].T.reshape(40,channels,3,3)
            x=torch.nn.functional.pad(x[:,1:1+channels],(1,1,1,1),mode="replicate")
            y=torch.nn.functional.conv2d(x,weights,self.coefs[0])
        else:
            y=torch.nn.functional.conv2d(x[:,:len(self.coefs)],self.coefs.T[:,:,None,None])
        y=y.reshape_as(b)*self.scale
        return y+self.mu-b if self.kind.endswith("_state") else y

@torch.no_grad()
def run(back):
    from .train import score
    fit=Bank("fit",back);val=Bank("val",back)
    # This origin is shared across both targets. The design contains the raw
    # future minus last observation and the last observation itself.
    mu=fit.h.mean((0,2,3,4),keepdim=True);s=fit.scale
    names=sorted({f for f,*_ in fit.meta})
    files=np.random.default_rng(512).permutation(names)
    sizes={round(len(names)*frac):frac for frac in (.25,.5,1.)}
    G=torch.zeros(121,121,device="cuda",dtype=torch.float64)
    XY=torch.zeros(121,80,device="cuda",dtype=torch.float64)
    included=[];rows=[];selected={}
    for number,f in enumerate(files,1):
        ix=[i for i in fit.warm if fit.meta[i][0]==f]
        included+=ix
        for part in np.array_split(ix,max(1,(len(ix)+7)//8)):
            h,b,m,mask=fit.inputs(part,1);y=fit.y[part]
            x=features(h,b,m,s,mu).permute(0,2,3,1).reshape(-1,121).double()
            v=torch.cat([((y-b)/s).flatten(1,2),((y-mu)/s).flatten(1,2)],1)
            v=v.permute(0,2,3,1).reshape(-1,80).double()
            G.addmm_(x.T,x);XY.addmm_(x.T,v)
        if number not in sizes:continue
        n=len(included)*32*64
        for k,d,target in [("linear_none",81,slice(0,40)),("linear_r",121,slice(0,40)),("linear_state",121,slice(40,80))]:
            g=G[:d,:d].cpu().numpy()/n;cross=XY[:d,target].cpu().numpy()/n
            singular=np.linalg.svd(g,compute_uv=False)
            for ridge in (0.,.00001,.001,.01):
                penalty=np.eye(d)*ridge;penalty[0,0]=0.
                coef=np.linalg.pinv(g+penalty,rcond=1e-12,hermitian=True)@cross
                ck=dict(back=back,kind=k,seed=0,tag="ols",scale=s,coef=torch.from_numpy(coef).float(),
                        mu=mu.cpu(),ridge=ridge,files=number)
                net=LinearHead(ck).cuda()
                scores={}
                for role,bank,indices in [("fit",fit,included),("val",val,val.warm)]:
                    z=score(net,bank,np.asarray(indices),0)
                    rows.append(dict(role=role,back=back,kind=k,files=number,fraction=sizes[number],
                            windows=len(indices),ridge=ridge,rank=int((singular>singular[0]*1e-12).sum()),**z))
                    scores[role]=z["mse"]
                if sizes[number]==1.:
                    if ridge==0.:torch.save(ck,FOLDER/(f"{back}-{k}-0-ols.pt"))
                    if scores["val"]<selected.get(k,float("inf")):
                        selected[k]=scores["val"];ck["tag"]="ridge";torch.save(ck,FOLDER/(f"{back}-{k}-0-ridge.pt"))
    pd.DataFrame(rows).to_csv(OUT/f"linear-source-{back}.csv",index=False)
    print(back,selected,flush=True)

if __name__=="__main__":
    configure()
    for b in ARMS:run(b)
    write_json(OUT/"linear-lock.json",{p.name:digest(p) for p in sorted(FOLDER.glob("*-linear_*.pt"))})
