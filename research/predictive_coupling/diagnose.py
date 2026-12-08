"""Offline only: compare the two Jacobian-transposed residuals at the identical frozen TS state."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from research.ts_residual_threshold.data import HERE as OLD, SEEDS, Source, configure, groups, load_model, read
from research.ts_residual_threshold.sampler import start

OUT = Path(__file__).parent/'results'


def components(err):
    x = err.double()
    def energy(v):
        return v.abs().square().flatten(1).mean(1)
    mean = x.mean(2,keepdim=True)
    spatial = x.mean((-1,-2),keepdim=True)
    out = {'all':energy(x),'u':energy(x[:,0]),'v':energy(x[:,1]),
           'temporal_mean':energy(mean),'dynamic':energy(x-mean),
           'spatial_mean':energy(spatial),'spatial_fluctuation':energy(x-spatial)}
    fy = torch.fft.fftfreq(x.shape[-2],device=x.device)
    fx = torch.fft.fftfreq(x.shape[-1],device=x.device)
    radius = (fy[:,None]**2+fx**2).sqrt()
    spec = torch.fft.fft2(x,norm='ortho')
    for name,mask in [('low',radius<.125),('mid',(radius>=.125)&(radius<.25)),('high',radius>=.25)]:
        out[name]=energy(spec*mask)
    for j in range(20):
        out[f'lead{j+1:02}']=energy(x[:,:,j])
    return out


def inner(a,b):
    return (a.double()*b.double()).flatten(1).sum(1)


def run():
    configure()
    settings=read(OLD/'settings.json')
    origin,n,files=next(groups('selection'))
    rows=[]; probes=[]
    for seed in SEEDS:
        model=load_model(seed)
        with Source('selection',seed).open(files) as src:
            for j in (1,n//2,n-1):
                h=src.observed(origin+20*j)
                src.history(h,j,origin)
                b,previous=src.issued(j,'raw'),src.issued(j-1,'raw')
                for t in (.0625,.125,.375):
                    level,z,_,_=start(model,h,previous,b,files,j,seed,settings['fixed'],t)
                    v=z.detach().requires_grad_(True)
                    ph,pf=level.read(v)
                    hparts=components(ph.double()-level.target.double())
                    # Future labels are accessed only in this offline diagnostic.
                    y=src.observed(origin+20*(j+1)).repeat(4,1,1,1,1)
                    fparts=components((level.base.double()+pf.double())-y.double())
                    grad=lambda loss:torch.autograd.grad(loss.sum(),v,retain_graph=True)[0].detach()
                    gh=grad(hparts['all'])
                    norm=inner(gh,gh).sqrt()
                    rms=norm/np.sqrt(v[0].numel())
                    keys=[dict(seed=seed,file=files[i%len(files)],draw=i//len(files),window=j+1,time=t)
                          for i in range(len(z))]
                    for name,l in fparts.items():
                        gf=grad(l); nf=inner(gf,gf).sqrt()
                        ghc=grad(hparts[name]) if name!='all' else gh
                        cross=inner(gh,gf); match=inner(ghc,gf)
                        vals=torch.stack([cross,cross/(norm*nf).clamp_min(1e-300),norm,nf,
                            match,match/(inner(ghc,ghc).sqrt()*nf).clamp_min(1e-300)],1).cpu().numpy()
                        rows.extend(dict(**k,component=name,dot=a[0],cos=a[1],h_norm=a[2],f_norm=a[3],
                                       matched_dot=a[4],matched_cos=a[5]) for k,a in zip(keys,vals))
                        if name=='all':dot=cross
                    for eta in (.001,.01,.25):
                        with torch.no_grad():
                            direction=gh/rms.to(gh).view(-1,1,1,1,1).clamp_min(1e-30)
                            hh,ff=level.read(z-eta*direction)
                            dh=(hh.double()-level.target.double()).square().flatten(1).mean(1)-hparts['all']
                            df=(level.base.double()+ff.double()-y.double()).square().flatten(1).mean(1)-fparts['all']
                            linear=-eta*dot/rms.clamp_min(1e-300)
                            vals=torch.stack([dh,df,linear,hparts['all'],fparts['all']],1).detach().cpu().numpy()
                        probes.extend(dict(**k,eta=eta,delta_h=a[0],delta_f=a[1],first_order=a[2],
                                           initial_h=a[3],initial_f=a[4]) for k,a in zip(keys,vals))
        print('frozen gradient diagnostic',seed,flush=True)
    d=pd.DataFrame(rows);q=pd.DataFrame(probes)
    d.to_csv(OUT/'gradients.csv.gz',index=False)
    q.to_csv(OUT/'finite-steps.csv.gz',index=False)
    ag=d.groupby(['time','component']).agg(n=('cos','size'),cos_mean=('cos','mean'),
        cos_p10=('cos',lambda v:v.quantile(.1)),cos_median=('cos','median'),cos_p90=('cos',lambda v:v.quantile(.9)),
        positive=('dot',lambda v:(v>0).mean()),dot_mean=('dot','mean'),matched_cos=('matched_cos','mean'))
    ag.to_csv(OUT/'gradient-summary.csv')
    steps=[]
    for (t,eta),g in q.groupby(['time','eta']):
        x=g.first_order;y=g.delta_f
        steps.append(dict(time=t,eta=eta,n=len(g),mean_delta_h=g.delta_h.mean(),mean_delta_f=y.mean(),
          mean_linear=x.mean(),h_improved=(g.delta_h<0).mean(),f_improved=(y<0).mean(),
          sign_agreement=((x>0)==(y>0)).mean(),correlation=x.corr(y),
          h_f_rank=g.delta_h.rank().corr(y.rank()),
          within_file_h_f_rank=np.mean([u.delta_h.rank().corr(u.delta_f.rank()) for _,u in g.groupby('file')])))
    pd.DataFrame(steps).to_csv(OUT/'step-summary.csv',index=False)

if __name__=='__main__':
    run()
