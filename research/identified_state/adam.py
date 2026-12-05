"""Matched one versus up to 64 Adam iterations on the same revealed quadratic."""
import time,sys
import numpy as np
import pandas as pd
import torch
from .core import *
from .fixed import Grid
from .score import delta_field,state_hash

TAGS=('adamQuad1','adamQuad64')


def step(g,h,z,m,v,t,cap):
    initial=np.linalg.norm(2*(g@z-h));gradient=initial
    for n in range(1,cap+1):
        grad=2*(g@z-h);grad*=min(1.,2./max(1e-30,np.linalg.norm(grad)))
        m=.9*m+.1*grad;v=.999*v+.001*grad**2;t+=1
        z=z-.03*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        gradient=np.linalg.norm(2*(g@z-h))
        if gradient<=max(1e-12,initial*1e-6):break
    return z,m,v,t,n,gradient


@torch.no_grad()
def run(role):
    grid=Grid();gg=grid.g.cpu().numpy()
    for seed in SEEDS:
        root=OUT/'scores'/role/str(seed);out=OUT/'optimization'/role/str(seed);out.mkdir(exist_ok=True,parents=True)
        local=CACHE/'optimization'/role/str(seed);local.mkdir(exist_ok=True,parents=True)
        for p in sorted(root.glob('*.csv.gz')):
            q=pd.read_csv(p);q=q[q.arm=='map'];name=q.file.iloc[0];sd=CACHE/'conditions'/role/name
            original=np.memmap(CACHE/'issued'/role/str(seed)/(name+'.f32'),dtype='f4',mode='r').reshape(-1,10,2,20,32,64)
            states={a:(np.zeros(64),np.zeros(64),np.zeros(64),0) for a in TAGS}
            meta=[];parts=[];leads=[];spec=[]
            with (local/(name+'.f32')).open('wb') as sink:
                for row in q.itertuples():
                    k=row.k
                    with np.load(sd/(str(k)+'.npz')) as f:
                        h,b=[torch.tensor(f[key],device=w.DEVICE) for key in ('H','B')]
                    ref=torch.tensor(original[row.offset].copy(),device=w.DEVICE)[None]
                    assert w.gpu_hash(ref[0])==row.issued
                    pending=[]
                    for a in TAGS:
                        w.sync();tic=time.perf_counter()
                        z=torch.from_numpy(states[a][0]).to(w.DEVICE)[None];field=ref+delta_field(grid.apply(z))
                        w.sync();ms=(time.perf_counter()-tic)*1000;cpu=field[0].cpu().contiguous()
                        offset=sink.tell()//(cpu.numel()*4);sink.write(cpu.numpy().tobytes());pending.append(field)
                        meta.append(dict(file=name,cohort=row.cohort,seed=seed,k=k,arm=a,issue=row.issue,snapshot=row.snapshot,
                                         labels_before=200*k,updates_before=k,offset=offset,issued=w.array_hash(cpu),
                                         state_before=state_hash(z),infer_ms=ms))
                    sink.flush()
                    truth=torch.from_numpy(np.load(sd/(str(k)+'-label.npy'))).to(w.DEVICE)
                    e=w.flat(truth-ref).transpose(1,2).flatten(2)/SCALE
                    for j,(a,field) in enumerate(zip(TAGS,pending)):
                        pa,l,f=metrics(field,ref,b,truth,h);parts.append(pa);leads.append(l);spec.append(f)
                        w.sync();tic=time.perf_counter()
                        hh=grid.rhs(e)[0].cpu().numpy();z,m,v,t=states[a]
                        new,m,v,t,n,res=step(gg,hh,z,m,v,t,1 if a=='adamQuad1' else 64)
                        nz=torch.from_numpy(new).to(w.DEVICE)[None];fitted=ref+delta_field(grid.apply(nz));w.sync()
                        meta[-2+j].update(update_and_refit_ms=1000*(time.perf_counter()-tic),steps=n,updates_after=k+1,
                              normal_residual=res,state_after=state_hash(nz),z_after=' '.join(format(v,'.17g') for v in new),
                              state_change=np.linalg.norm(new-z),fit_after=float((truth-fitted).double().square().mean()))
                        states[a]=new,m,v,t
            np.savez_compressed(out/(name+'.npz'),parts=np.stack(parts),lead=np.stack(leads),spectrum=np.stack(spec),
                          bands=list(BANDS),part_names=PARTS,lead_names=['mse','reference','step_mse'],spectrum_names=SPEC)
            pd.DataFrame(meta).to_csv(out/(name+'.csv.gz'),index=False)
        print('Adam matched',role,seed,flush=True)


if __name__=='__main__':
    w.setup()
    for role in sys.argv[1:]:run(role)
