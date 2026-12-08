"""Identification versus propagation of an offline residual state, scored on identical leads."""
import pandas as pd
import torch
from .common import OUT, WEIGHTS, Forecast, panel
from .operator import neighbors


def flat(z): return z.movedim(1,-1).reshape(-1,z.shape[1])


def observable(h,b,s):
    a=h[:,:,-1:]
    d=s-b
    return torch.cat([b-a,d,torch.cat([d[:,:,:1],d[:,:,:-1]],2),s-s[:,:,:1]]+
                     [(h[:,:,k:k+1]-a).expand_as(d) for k in (0,5,10,15,18)]+
                     [torch.ones_like(d[:,:1])],1)


def state(z,kind):
    if kind=="pixel": return z
    return torch.cat([z]+neighbors(z,1)+neighbors(z,3),1)


def solve(g,n):
    xx=g[:-n,:-n];xy=g[:-n,-n:]
    return torch.linalg.solve(xx+torch.diag(xx.diag()*.002+1e-10),xy).float()


@torch.inference_mode()
def main():
    simple=Forecast("simple",42,None)
    gram={}; weights={};rows=[]
    for role in ("fit","validation","calibration"):
        h,b,y,meta=panel(role)
        for i in range(0,len(h),8):
            x,base,t=h[i:i+8],b[i:i+8],y[i:i+8]
            s,_=simple.issue(x,base); e=t-s
            u=observable(x,base,s)
            if role=="fit":
                pairs={"init":(flat(u[:,:,0]),flat(e[:,:,0])),"direct":(flat(u[:,:,1:]),flat(e[:,:,1:]))}
                last=e[:,:,:-1].transpose(1,2).flatten(0,1)
                for kind in ("pixel","stencil"):
                    st=state(last,kind).unflatten(0,(len(x),19)).transpose(1,2)
                    pairs[kind]=(flat(torch.cat([u[:,:,1:],st],1)),flat(e[:,:,1:]))
                for k,(a,z) in pairs.items():
                    q=torch.cat([a,z],1)
                    g=(q.T@q).double()
                    gram[k]=g if k not in gram else gram[k]+g
            else:
                for kind in ("direct","pixel","stencil"):
                    for interval in ([0] if kind=="direct" else [0,1,2,4,8,20]):
                        p=(u[:,:,0].movedim(1,-1)@weights["init"]).movedim(-1,1)
                        for j in range(1,20):
                            if interval and (j-1)%interval==0: p=e[:,:,j-1]
                            a=u[:,:,j] if kind=="direct" else torch.cat([u[:,:,j],state(p,kind)],1)
                            p=(a.movedim(1,-1)@weights[kind]).movedim(-1,1)
                            z=(e[:,:,j]-p).square().mean((1,2,3)).tolist()
                            base_mse=e[:,:,j].square().mean((1,2,3)).tolist()
                            for m,v,v0 in zip(meta[i:i+8],z,base_mse):
                                rows.append((role,m["file"],m["start"],kind,interval,j+1,v,v0))
        if role=="fit":
            weights={k:solve(g,2) for k,g in gram.items()}
            torch.save({k:v.cpu() for k,v in weights.items()},WEIGHTS/"state-transition.pt")
    pd.DataFrame(rows,columns=["role","file","start","kind","interval","lead","mse","base"]).to_csv(OUT/"transition.csv.gz",index=False)


if __name__=="__main__":main()
