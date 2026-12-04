"""Independent field reductions, chronological receipts and training coverage."""
import hashlib,sys
import numpy as np
import pandas as pd
import torch
from PIL import Image
from .common import *
from .model import SPECS
from .train import path


def check_fits():
    lock=read_json(OUT/'freeze.json')
    assert lock['protocol']==digest(HERE/'protocol.json') and lock['panels']==digest(OUT/'panels.json')
    if (OUT/'map-freeze.json').exists():
        extra=read_json(OUT/'map-freeze.json')
        assert extra['original']==digest(OUT/'freeze.json')
        lock['arms']=lock['arms']+['map'];lock['weights'].update(extra['weights'])
    receipts=[];curves=[]
    for arm in lock['arms']:
        for seed in SEEDS:
            loc=path(arm,seed);r=read_json(loc/'fit.json')
            rng=np.random.default_rng(seed)
            for order in r['orders']:
                ix=rng.permutation(r['n'])
                assert len(set(ix))==r['n'] and hashlib.sha256(ix.tobytes()).hexdigest()==order
            assert len(r['orders'])==r['epochs'] and r['exposures']==r['epochs']*r['n']
            assert r['mse']==min(row['validation'] for row in r['curve'])
            assert digest(loc/'best.pt')==r['sha']==lock['weights'][str((loc/'best.pt').relative_to(OUT))]
            assert r['c0']==digest(data.OUT/'C'/'200'/'direct0'/str(seed)/'best.pt')
            g=r['initial_gradients']
            assert g[0]['out.weight']>0 and max(v['forecast.weight'] for v in g[1:])>0
            if arm in ('linear','single','latent','two','four'):
                assert max(v['terminal.2.weight'] for v in g)>0
                assert max(v['state.weight'] for v in g)>0
            receipts.append({k:v for k,v in r.items() if k not in ('orders','curve','initial_gradients')})
            curves.extend(dict(arm=arm,seed=seed,**row) for row in r['curve'])
    pd.DataFrame(receipts).to_csv(OUT/'fits.csv',index=False)
    pd.DataFrame(curves).to_csv(OUT/'curves.csv.gz',index=False)
    return len(receipts)


def fieldhash(v):
    return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()


def mmap(role,arm,seed,n):
    return np.memmap(CACHE/'issued'/role/arm/(str(seed)+'.f32'),dtype='f4',mode='r',shape=(n,N,2,20,32,64))


def calc(field,y,base,b,h,j):
    def take(x,k):
        return x[k//20,:,k%20].astype('f8') if k>=0 else h[:,-1].astype('f8')
    z,yy,c,bb=[take(v,j) for v in (field,y,base,b)]
    e=yy-c;d=z-c
    truth_step=yy-take(y,j-1)
    residuals=[(yy-z)**2,(yy-bb)**2,e**2,2*d*e,d**2]
    for now,seq in [(z,field),(bb,b),(c,base)]:
        residuals.append((truth_step-now+take(seq,j-1))**2)
    return np.stack([q.mean((-2,-1)) for q in residuals],-1)


def issued(role):
    root=OUT/'scores'/role
    (h,b,y),ids,prev,clocks=stream(role)
    h,b,y=[x.cpu().numpy() for x in (h,b,y)];n=len(ids)
    old=[('-', '-') if k<0 else (fieldhash(b[k]),fieldhash(y[k]-b[k])) for k in prev.cpu().tolist()]
    common=[(fieldhash(hh),fieldhash(bb),fieldhash(yy-bb)) for hh,bb,yy in zip(h,b,y)]
    lock=read_json(OUT/'freeze.json')
    arms=set(lock['arms'])|{'C0','Native','hold','motion'}|{a+'-zero' for a in ('PD','PF','GD','GF')}|{'GF-'+s for s in ('reverse','bias','early','late')}
    arms|={a+'-noendpoint' for a in ('latent','linear','single')}
    if lock['allow_A1']:arms|={a+'-A1' for a in ['none','always','GF','latent','single','two']+(['four'] if 'four' in lock['arms'] else [])}
    assert {p.name for p in root.iterdir()}==arms
    count=0;maxdiff=0.
    for tag in sorted(arms):
        arm=tag.split('-')[0];active=tag.endswith('-A1')
        for seed in SEEDS:
            z=mmap(role,tag,seed,n);base=mmap(role,'C0',seed,n)
            meta=pd.read_csv(root/tag/(str(seed)+'.csv.gz'));v=np.load(root/tag/(str(seed)+'.npz'))['v']
            assert v.shape==(n,2,L,8) and np.isfinite(v).all()
            diff=np.abs(v[...,2]-v[...,0]-v[...,3]+v[...,4]).max()
            assert diff<2e-10
            maxdiff=max(maxdiff,float(diff))
            for i,row in enumerate(meta.itertuples(index=False)):
                k=ids[i][2]//L
                assert row.file==ids[i][0] and row.start==k*L and getattr(row,'round')==k+1
                assert row.H==common[i][0] and row.B==common[i][1] and row.label==common[i][2]
                assert row.issued==fieldhash(z[i]) and row.C0==fieldhash(base[i])
                if not k and arm in SPECS and arm!='always':assert row.issued==row.C0
                if role=='assessment' and arm=='C0':
                    archived=data.OUT/'online'/role/'200'/'direct0A0'/(str(seed)+'.csv.gz')
                    if i==0:prevlog=pd.read_csv(archived)
                    assert row.issued==prevlog.iloc[i].issued
                stored=(row.old_B,row.old_R)
                assert stored==(old[i] if arm in SPECS and SPECS[arm][2]!='none' else ('-','-'))
                assert row.source_start==(row.start-L if k else -1) and row.revealed_frames==row.start+L
                if k:
                    assert abs(row.issue-row.source_issue-L*DT)<2e-5
                    assert np.array_equal(h[i],y[i-1,-1])
                assert row.updates==int(active)*max(0,k-(arm!='always'))
                assert row.updates_after==row.updates+int(active and (k>0 or arm=='always'))
                for j in {0,199,(17*i+seed)%200}:
                    np.testing.assert_allclose(calc(z[i],y[i],base[i],b[i],h[i],j),v[i,:,j],rtol=2e-10,atol=2e-12)
                count+=1
    for pic in (OUT/'analysis'/role).glob('*.png'):assert Image.open(pic).size==(1600,640)
    save_json(OUT/(role+'-audit.json'),dict(issues=count,arms=len(arms),all_hashes=True,all_lead_identity_error=maxdiff,
               independent_reduction='first, last and rotating lead; both channels, all eight metrics on every forecast'))
    print('verified',role,count,flush=True)


if __name__=='__main__':
    setup()
    for task in sys.argv[1:]:
        if task=='fit':print(check_fits(),'audited fits',flush=True)
        else:issued(task)
