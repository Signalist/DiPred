"""Separate post-reveal upper bounds using float64 sufficient statistics; never exported as forecasts."""
import sys
from .core import *
from .panels import stream
from .score import families
from .model import Factors,LinearFactors,OutputLinear,identify
from .fixed import Grid


def double_factor(f):
    if isinstance(f,Factors):return Factors(f.a.double(),f.t.double())
    return LinearFactors(f.c.double(),f.f.double(),f.g.double())


@torch.no_grad()
def run(role):
    out=[]
    src=stream(role);grid=Grid()
    for s in SEEDS:
        nets,cfg=families(s);nets['linear']=OutputLinear(False).to(w.DEVICE)
        p=Panel(role,s,src)
        for a in ['grid','ordinary','cross','cosa','linear']:
            lam=w.read_json(OUT/'grid.json')['ridge'] if a=='grid' else cfg['ridge'][a]
            prior=None
            for i,row in enumerate(p.ids):
                if role not in ('fit','selection'):
                    assert (OUT/'scores'/role/str(s)/(row[0]+'.npz')).exists()
                e=p.e[i:i+1].double()
                if a=='grid':
                    g=grid.g[None];h=grid.rhs(e)
                else:
                    f=double_factor(nets[a](*p.items(slice(i,i+1))));g=f.gram();h=f.rhs(e)
                val,u=torch.linalg.eigh((g+g.transpose(1,2))/2)
                keep=val>val[:,-1:]*1e-12
                proj=u.transpose(1,2)@h[:,:,None]
                oz=(u@(torch.where(keep,proj.squeeze(-1)/val.clamp_min(1e-30),0.)[:,:,None])).squeeze(-1)
                if row[2]==0:prior=torch.zeros_like(oz)
                legal=prior
                new=identify(g,h,lam,prior if a=='grid' else None)
                def loss(z):
                    return float((e.square().mean()-2*(h*z).sum()+(z[:,:,None]*(g@z[:,:,None])).sum())*SCALE**2)
                base=float(e.square().mean()*SCALE**2);best=loss(oz);issued=loss(legal)
                assert best<=min(issued,base)+2e-12
                out.append(dict(role=role,cohort=role+'_'+row[1] if role in ('long','expanded','confirm') else role,
                           file=row[0],seed=s,k=row[2]//200,arm=a,base=base,legal=issued,oracle=best,support_fit=loss(new),
                           numeric_rank=int(keep.sum()),estimated_norm=float(legal.norm()),oracle_norm=float(oz.norm())))
                prior=new
    pd.DataFrame(out).to_csv(OUT/('oracle-'+role+'.csv.gz'),index=False);print('offline oracle',role,len(out),flush=True)


if __name__=='__main__':
    w.setup()
    for r in sys.argv[1:]:run(r)
