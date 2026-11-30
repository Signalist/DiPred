"""Paired-prefix advection/dispersive diffusion. Forecast objects receive only the physical prefix."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .core import OUT, ROOT, WEIGHTS
from .propagate import ModalMemory, Model, accumulate, regress, stage

WAVES=np.array([[1,0],[3,1],[5,-1],[7,2]])
ARMS=('native','background','diagonal','ordered','reversed','shared','null','even','parity',
      'paritylock','evenlock','blockreset','reencode','bridge')
BACKBONES=('population','bulk')
PROBS=(1.,.5)
SPANS={'first20':(0,20),'mean200':(0,200),'tail200':(160,200),'mean400':(0,400),
       'tail400':(360,400),'mean800':(0,800),'tail800':(760,800)}
CONF=OUT/'controlled_freeze.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cohort(seed,n,horizon,outside=False):
    rng=np.random.default_rng(seed)
    vel=rng.uniform(.14,.21,n) if not outside else rng.uniform(.214,.237,n)
    vel*=rng.choice([-1,1],n)
    cross=rng.uniform(-.04,.04,n)
    dispersion=rng.uniform(.00035,.00075,n)*np.sign(vel)
    omega=vel[:,None]*WAVES[:,0]+cross[:,None]*WAVES[:,1]+dispersion[:,None]*WAVES[:,0]**3
    decay=rng.uniform(4e-6,1.2e-5,n)[:,None]*np.square(WAVES).sum(1)
    phase=rng.uniform(0,2*np.pi,(n,2,4))
    amp=rng.uniform(.004,.012,(n,2,4))
    init=amp*np.exp(1j*phase)
    def snapshots(times,sign):
        times=np.asarray(times)[None,None,:,None]
        z=init[:,:,None,:]*np.exp((-decay[:,None,None,:]+1j*sign*omega[:,None,None,:])*times)
        return encode(torch.from_numpy(z))
    x=snapshots(range(-19,1),1)
    return x,snapshots(range(1,horizon+1),1),snapshots(range(1,horizon+1),-1)


def encode(z):
    # Orthogonal cos/sin coordinates; all physical-grid scores follow by Parseval.
    return torch.view_as_real(z.contiguous()).flatten(-2).unsqueeze(3).float()


def decode(z):
    return torch.view_as_complex(z.squeeze(3).double().unflatten(-1,(4,2)).contiguous())


def grid(z):
    y,x=torch.meshgrid(torch.arange(32,dtype=z.dtype)*2*torch.pi/32,torch.arange(64,dtype=z.dtype)*2*torch.pi/64,indexing='ij')
    waves=torch.as_tensor(WAVES)
    phi=waves[:,0,None,None]*x+waves[:,1,None,None]*y
    basis=torch.stack([phi.cos(),-phi.sin()],1).reshape(8,32,64)*2**.5
    return torch.einsum('bctk,kyx->bctyx',z.squeeze(3),basis.to(z))


class FrozenBackbone:
    def __init__(self,kind,pop):
        self.kind=kind
        self.population=pop
    def __call__(self,h):
        z=decode(h)
        if self.kind=='population':
            lam=self.population[None,None,:].expand(len(h),1,-1)
        else:
            # Fit one bulk advection velocity to accessible field differences, leaving dispersion unresolved.
            pairs=(z[:,:,1:]*z[:,:,:-1].conj()).sum((1,2))
            powers=pairs.abs()
            w=torch.as_tensor(WAVES,dtype=torch.float64).expand(len(h),-1,-1)
            g=w.transpose(1,2)@(powers[:,:,None]*w)
            rhs=w.transpose(1,2)@(powers*pairs.angle())[:,:,None]
            vel=torch.linalg.solve(g+1e-12*torch.eye(2),rhs)
            phase=(w@vel)[:,None,:,0]
            lam=torch.exp(1j*phase-8e-6*w.square().sum(-1)[:,None])
        lead=torch.arange(1,21)[None,None,:,None]
        return encode(z[:,:,-1:] * lam[:,:,None]**lead)


def setup(arm,weights,x,horizon):
    mu=torch.zeros_like(x[:,:,:1])
    model=Model(arm,weights)
    model.initialize(x,mu,horizon)
    return model,mu


def issue(arm,weights,x,native,horizon,stats=None,y=None):
    model,mu=setup(arm,weights,x,horizon)
    h=x
    path=[]
    for t in range(0,horizon,20):
        b=native(h);c=torch.zeros_like(b)
        if arm=='native':
            v=b
        else:
            f=model.features(x,h,b,t,mu,c)
            if arm=='background':
                # With identical available memory, retain the background and instantaneous scale covariates only.
                f[...,2:4]=0
            if stats is not None:accumulate(stats,f,y[:,:,t:t+20]-b,t)
            v=b+torch.einsum('bctyxk,ck->bctyx',f,weights[stage(t)])
        path.append(v)
        h=v
    return torch.cat(path,2)


def nfeatures(arm):
    return 7 if arm in ('null','even','parity','paritylock','evenlock') else 6 if arm=='bridge' else 5


def weightfile(fitseed):
    return WEIGHTS/('controlled.pt' if fitseed==71301 else f'controlled_{fitseed}.pt')


def fit(fitseed):
    x,y1,y2=cohort(fitseed,48,200)
    z=decode(x)
    pop=(z[:,:,1:]*z[:,:,:-1].conj()).sum((0,1,2))/z[:,:,:-1].abs().square().sum((0,1,2))
    # A population backbone learned from training prefixes, held fixed in all subsequent rollouts.
    bank={'population_coef':pop}
    for backbone in BACKBONES:
        native=FrozenBackbone(backbone,pop)
        for prob in PROBS:
            for arm in ARMS:
                k=nfeatures(arm)
                weights=torch.zeros(3,2,k)
                if arm!='native':
                    stats=[torch.zeros(3,2,k,k,dtype=torch.float64),torch.zeros(3,2,k,dtype=torch.float64)]
                    for _ in range(2):
                        issue(arm,weights,x,native,200,stats,prob*y1+(1-prob)*y2)
                        weights=regress(stats)
                bank[backbone,prob,arm]=weights
    torch.save(bank,weightfile(fitseed))


def score(split,seed,n,outside=False,fitseed=71301):
    bank=torch.load(weightfile(fitseed),map_location='cpu')
    x,pos,neg=cohort(seed,n,800,outside)
    pos,neg=pos.double(),neg.double()
    out=[]; curves=[]; spatial=[]
    for backbone in BACKBONES:
        native=FrozenBackbone(backbone,bank['population_coef'])
        for prob in PROBS:
            mean=prob*pos+(1-prob)*neg
            for arm in ARMS:
                pred=issue(arm,bank[backbone,prob,arm],x,native,800)
                if not torch.isfinite(pred).all():raise ValueError((backbone,prob,arm))
                pred=pred.double()
                def fieldsq(z):
                    return z.double().square().sum((-1,-2)).mean(1)
                risk=prob*fieldsq(pred-pos)+(1-prob)*fieldsq(pred-neg)
                excess=fieldsq(pred-mean);floor=prob*(1-prob)*fieldsq(pos-neg)
                error=(risk-excess-floor).abs().max().item()
                torch.testing.assert_close(risk,excess+floor,rtol=2e-12,atol=1e-16)
                def blocks(z):
                    return z.squeeze(3).unflatten(2,(-1,20))
                bp,bt,bn=map(blocks,(pred,pos,neg))
                center=lambda z:z-z.mean(3,keepdim=True)
                def benergy(z):
                    return z.double().square().sum(-1).mean((1,3))
                cp,ct,cn=map(center,(bp,bt,bn))
                pe,te=benergy(cp),prob*benergy(ct)+(1-prob)*benergy(cn)
                def cosine(y):
                    return (cp*y).double().sum(-1).mean((1,3))/(pe*benergy(y)).sqrt().clamp_min(1e-20)
                phase=prob*cosine(ct)+(1-prob)*cosine(cn)
                fm=prob*benergy(cp-ct)+(1-prob)*benergy(cp-cn)
                key=dict(split=split,backbone=backbone,prob=prob,arm=arm,fitseed=fitseed)
                for span,(lo,hi) in SPANS.items():
                    zz=slice(lo//20,hi//20)
                    vals=torch.stack([risk[:,lo:hi].mean(1),excess[:,lo:hi].mean(1),floor[:,lo:hi].mean(1),
                        fm[:,zz].mean(1),pe[:,zz].mean(1),te[:,zz].mean(1),phase[:,zz].mean(1)],1).numpy()
                    for i,v in enumerate(vals):
                        out.append(dict(key,track=i,span=span,**dict(zip(
                            ['mse','excess','irreducible','fluct','pred_energy','truth_energy','phase'],v))))
                for j,(r,ex,fl) in enumerate(torch.stack([risk,excess,floor]).mean(1).T.numpy()):
                    curves.append(dict(key,lead=j+1,risk=r,excess=ex,floor=fl))
                # Verify physical-grid Parseval and evaluate the spatial amplitude distribution.
                for t in (0,180,380,780):
                    pp,yy,nn=(grid(q[:,:,t:t+20]) for q in (pred,pos,neg))
                    physical=prob*(pp-yy).square().mean((1,2,3,4))+(1-prob)*(pp-nn).square().mean((1,2,3,4))
                    assert torch.allclose(physical.double(),risk[:,t:t+20].mean(1),rtol=3e-5,atol=1e-10)
                    def mass(z):
                        e=center_grid(z).square().mean((1,2))
                        m=torch.nn.functional.avg_pool2d(e,4).flatten(1)
                        return m/m.sum(1,keepdim=True).clamp_min(1e-22)
                    def center_grid(z):return z-z.mean(2,keepdim=True)
                    tv=.5*(prob*(mass(pp)-mass(yy)).abs().sum(1)+(1-prob)*(mass(pp)-mass(nn)).abs().sum(1))
                    for i,v in enumerate(tv.tolist()):spatial.append(dict(key,track=i,first=t+1,tv=v))
    suffix=split if fitseed==71301 else f'{split}_{fitseed}'
    pd.DataFrame(out).to_csv(OUT/f'controlled_{suffix}.csv.gz',index=False)
    pd.DataFrame(curves).to_csv(OUT/f'controlled_curve_{suffix}.csv.gz',index=False)
    pd.DataFrame(spatial).to_csv(OUT/f'controlled_location_{suffix}.csv.gz',index=False)


def manifest():
    names=['controlled.py','propagate.py','core.py','weights/controlled.pt','weights/controlled_78221.pt','weights/controlled_22207.pt']
    return {name:digest(ROOT/name) for name in names}


def freeze():
    if not (OUT/'controlled_dev.csv.gz').is_file():
        raise RuntimeError('Development screening must complete before the confirmation freeze.')
    contents=dict(files=manifest(),development_sha=digest(OUT/'controlled_dev.csv.gz'),cohorts=[
        dict(split='confirm',seed=892601,n=40,outside=False),
        dict(split='confirm_shift',seed=415803,n=40,outside=True)],
        training_seeds=[71301,78221,22207],primary='paired 200-frame MSE; sign-dependent correction compared with even, shared, shuffled and diagonal arms',
        secondary='400/800 frames; excess over twin floor, block-centered MSE and phase; two frozen backbones')
    if CONF.exists() and json.loads(CONF.read_text())!=contents:
        raise RuntimeError('Existing confirmation manifest differs')
    CONF.write_text(json.dumps(contents,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['train','dev','freeze','confirm'])
    parser.add_argument('--fitseeds',nargs='+',type=int,default=[71301])
    args=parser.parse_args()
    torch.set_num_threads(2)
    with torch.no_grad():
        if args.action=='train':
            for fitseed in args.fitseeds:fit(fitseed)
        elif args.action=='dev':score('dev',59114,16)
        elif args.action=='freeze':freeze()
        else:
            data=json.loads(CONF.read_text())
            assert data['files']==manifest() and data['development_sha']==digest(OUT/'controlled_dev.csv.gz')
            for fitseed in data['training_seeds']:
                for spec in data['cohorts']:score(**spec,fitseed=fitseed)
