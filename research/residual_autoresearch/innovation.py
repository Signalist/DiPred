"""OFFLINE file-cross-fitted innovations relative to an identified single-step transition."""
import pandas as pd
import torch
from research.temporal_residual.data import simple
from .state_train import dataset
from .record import OUT,MODELS,experiment

def rows(x): return x.permute(0,1,3,4,2).reshape(-1,x.shape[2])


def build(x,t):
    # Source target is E/.02. All variants share leads 3..20 and the same spatial sample.
    u=x[:,2:];prev=t[:,:,1:-1].transpose(1,2);old=t[:,:,:-2].transpose(1,2)
    def dx(a,dim):
        pad=torch.cat([a.narrow(dim,0,1),a],dim)
        return pad.diff(dim=dim)
    core=[u,prev,dx(prev,3),dx(prev,4)]
    legal=[u,dx(u,3),dx(u,4),u[:,:,:2]*u[:,:,-2:],u[:,:,6:8]*u[:,:,-2:]]
    views=dict(legal=legal,acceleration=legal+[prev-old,dx(prev-old,3),dx(prev-old,4)],
               orderless=legal+[prev+old,dx(prev+old,3),dx(prev+old,4)])
    def sampled(parts):return rows(torch.cat(parts,2)[:,:,:,::2,::2]).double()
    return sampled(core),{k:sampled(v) for k,v in views.items()},sampled([t[:,:,2:].transpose(1,2)])


def accumulate(acc,x,y):
    z=torch.cat([x,y],1);g=z.T@z
    return g if acc is None else acc+g


def solve(g):
    xx=g[:-2,:-2];return torch.linalg.solve(xx+torch.diag(.005*xx.diag()+1e-8),g[:-2,-2:])


@torch.inference_mode()
def main():
    spec=simple(42)
    with experiment("I-X-271","S-LT-271-1000","Can past velocity of a measured residual explain held-out innovations?",dict(seed=271,simple_seed=42,fold="sorted source filenames modulo two",leads="3..20",source_selection="every seventh of 29")) as cost:
        x,e,m=dataset("fit",spec)
        files=sorted(set(a["file"] for a in m))
        folds=[[i for i,a in enumerate(m) if files.index(a["file"])%2==k and i%29%7==0] for k in (0,1)]
        gs=[]
        for ids in folds:
            g=None
            for block in torch.tensor(ids).split(4):
                a,_,y=build(x[block],e[block]);g=accumulate(g,a,y)
            gs.append(g)
        priors=[solve(g) for g in gs];extra={};rows_out=[]
        for k,ids in enumerate(folds):
            for block in torch.tensor(ids).split(4):
                a,views,y=build(x[block],e[block])
                eta=y-a@priors[1-k]
                for name,f in views.items():extra[name]=accumulate(extra.get(name),f,eta)
        w={name:solve(g) for name,g in extra.items()};base=solve(sum(gs))
        torch.save(dict(base=base.cpu(),
                        fold_files=[files[::2],files[1::2]],weights={k:v.cpu() for k,v in w.items()}),OUT/"oracle"/"innovation-coeff.pt")
        for role in ("validation","calibration"):
            x,e,m=dataset(role,spec)
            for i in range(0,len(m),4):
                ids=m[i:i+4];a,views,y=build(x[i:i+4],e[i:i+4])
                eta=y-a@base
                for name in ["zero"]+list(w):
                    remain=eta if name=="zero" else eta-views[name]@w[name]
                    for r,v in zip(ids,remain.reshape(len(ids),18,-1).square().mean(2).cpu().numpy()):
                        for lead,value in enumerate(v,3):rows_out.append((role,r["file"],r["start"],name,lead,value*.02**2))
        dest=OUT/"oracle"/"OFFLINE-crossfit-innovation.csv.gz"
        pd.DataFrame(rows_out,columns="role file start view lead mse".split()).to_csv(dest,index=False)
        cost.update(result=dest.name)

if __name__=="__main__":main()
