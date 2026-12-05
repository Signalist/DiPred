"""Public local correction API; the target-free geometry is shared across readouts."""
import torch
from local_credit_model import HERE,Coeff,LIB,Library,tiles,undo,perpendicular,features,file_hash

class LocalIssue:
    def __init__(self,kinds=('native1','extra1','native4','extra4','history4'),modes=('signed',),seeds=(42,)):
        self.heads={}
        self.library=None
        for k in kinds:
            for m in modes:
                for s in seeds:
                    fp=HERE/f'{k}_{m}_{s}.pt'
                    if not fp.exists():raise FileNotFoundError(fp)
                    n=Coeff(m).cuda().eval()
                    n.load_state_dict(torch.load(fp,map_location='cuda')['weights'])
                    self.heads[(k,m,s)]=n

    @torch.inference_mode()
    def from_local(self,base,p,f):
        out={'fforma6':base};coef={}
        for (k,m,s),n in self.heads.items():
            key=f'{k}_{m}_{s}';ix=LIB[k]
            c=n(f[:,:,ix]);coef[key]=c
            out[key]=base+undo((c[...,None]*p[:,:,ix]).sum(2))
        for s in set(t[2] for t in self.heads):
            old=f'history4_signed_{s}' if f'history4_signed_{s}' in out else 'history4_signed_42'
            for k in ('native1','extra1','native4','extra4'):
                j=f'{k}_signed_{s}'
                if old in out and j in out:out[f'history4_plus_{j}']=out[old]+(out[j]-base)
        return out,coef

    @torch.inference_mode()
    def __call__(self,x,b,v):
        if self.library is None:self.library=Library()
        base,raw=self.library(x,b,v)
        p=perpendicular(tiles(raw,'local'))
        return self.from_local(base,p,features(x,base,p))[0]
