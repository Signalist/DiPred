"""Recompute field hashes, causal inputs and physical reductions independently of scoring."""
import hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from research.window_transfer.verify import fieldhash
from .common import *
from .model import CONTROLS,correction
from .train import location,restore
from .online import Online
from .score import History,BASE,SWAP
from .metrics import PARTS,SPEC


def fits():
    a=w.read_json(OUT/'A0-freeze.json');lock=w.read_json(OUT/'freeze.json');out=[]
    for file,sha in lock['code'].items():assert w.digest(HERE/file)==sha
    assert lock['A0']==w.digest(OUT/'A0-freeze.json') and lock['registry']==w.digest(OUT/'registry.json')
    for name in a['arms']:
        for s in SEEDS:
            loc=location(name,s);rec=w.read_json(loc/'fit.json');rng=np.random.default_rng(s);n=rec['targets']
            assert rec['selected']==np.argmin([r['mse'] for r in rec['curve']]) and n==160
            for r in rec['curve'][1:]:
                order=rng.permutation(n)
                assert len(set(order))==n and hashlib.sha256(order.tobytes()).hexdigest()==r['order']
            assert a['weights'][f'{name}/{s}']==rec['sha']==w.digest(loc/'best.pt')
            out.append(dict(arm=name,seed=s,epochs=rec['epochs'],selected=rec['selected'],params=rec['params'],
                    validation=rec['curve'][rec['selected']]['mse'],exposures=n*rec['epochs'],updates=(n//16)*rec['epochs'],
                    seconds=sum(r['seconds'] for r in rec['curve'][1:])))
    pd.DataFrame(out).to_csv(OUT/'fit-summary.csv',index=False)


def unpack(x):
    return x.transpose(1,0,2,3,4).reshape(2,200,32,64)


def independent(z,b,ref,y,part,sp):
    z,b,ref,y=[unpack(q).astype('f8') for q in (z,b,ref,y)]
    for j,(lo,hi) in enumerate(BANDS.values()):
        e=(y-ref)[:,lo:hi];d=(z-ref)[:,lo:hi];raw=(y-b)[:,lo:hi]
        def pieces(x):
            m=x.mean(1,keepdims=True);return m,x-m
        a,c=pieces(e);j0,j1=pieces(d);u,v=pieces(raw);f0,f1=pieces(e-d)
        def dot(x,y):return (x*y).mean((1,2,3))
        for name,val in [('raw_mean',dot(u,u)),('raw_var',dot(v,v)),('target_mean',dot(f0,f0)),('target_var',dot(f1,f1)),
                         ('dir_mean',2*dot(a,j0)),('dir_var',2*dot(c,j1)),('delta_mean',dot(j0,j0)),('delta_var',dot(j1,j1))]:
            np.testing.assert_allclose(part[j,:,PARTS.index(name)],val,rtol=2e-9,atol=2e-13)
    q=np.abs(np.fft.rfft(y-z,axis=1)/200)**2;q[:,1:-1]*=2
    check=np.stack([q[:,i:j].sum(1).mean((-1,-2)) for i,j in [(0,1),(1,5),(5,21),(21,101)]],-1)
    np.testing.assert_allclose(check,sp,rtol=1e-9,atol=2e-13)


def verify(role,phase):
    settings=w.read_json(OUT/'A0-freeze.json');frozen=w.read_json(OUT/'reference.json')['choice'];lock=w.read_json(OUT/'freeze.json')
    arms=list(BASE)+list(SWAP)+settings['arms']+(['uniform'] if 'pool' in settings['arms'] else [])+(['joint'] if settings['joint'] else [])
    if phase=='A1':arms=['online_'+x for x in lock['choices']]
    counts=dict(records=0,prior_exact=0,numpy_fft_decompositions=0,clock_snapshots=0,updates=0)
    lib=w.read_json(OUT/'registry.json')['pairs'];selected=set(lib)
    (h,b,y),ids,_,t=stream(role);h,b,y=[x.cpu().numpy() for x in (h,b,y)]
    for seed in SEEDS:
        root=OUT/'scores'/phase/role/str(seed)
        file_names=list(dict.fromkeys(r[0] for r in ids))
        assert {p.name[:-4] for p in root.glob('*.npz')}==set(file_names)
        for name in file_names:
            meta=pd.read_csv(root/(name+'.csv.gz'));ix=[i for i,r in enumerate(ids) if r[0]==name]
            assert len(meta)==len(arms)*4
            pred=np.memmap(CACHE/'issued'/phase/role/str(seed)/(name+'.f32'),dtype='f4',mode='r').reshape(-1,10,2,20,32,64)
            hashes=[fieldhash(x) for x in pred]
            gold=pd.read_csv(age.OUT/'scores'/role/str(seed)/(name+'.csv.gz'))
            parent_fields=np.memmap(age.CACHE/'issued'/role/str(seed)/(name+'.f32'),dtype='f4',mode='r').reshape(-1,10,2,20,32,64)
            with np.load(root/(name+'.npz')) as offline:part,lead,freq=offline['parts'],offline['lead'],offline['spectrum']
            assert np.isfinite(part).all() and np.isfinite(freq).all()
            def col(key):return part[...,PARTS.index(key)]
            np.testing.assert_allclose(col('net_mean')+col('net_var'),col('ref_mse')-col('mse'),rtol=1e-8,atol=2e-13)
            np.testing.assert_allclose(col('mse'),col('target_mean')+col('target_var'),rtol=1e-9,atol=2e-13)
            np.testing.assert_allclose(freq.sum(-1),part[:,0,:,PARTS.index('mse')],rtol=1e-9,atol=2e-13)
            for k,i in enumerate(ix):
                sub=meta[meta.k==k];assert set(sub.arm)==set(arms) and len(sub)==len(arms)
                sd=CACHE/'conditions'/role/name;sp=sd/(str(k)+'.npz')
                assert set(sub.snapshot)=={w.digest(sp)} and set(sub.current_B)=={fieldhash(b[i])}
                with np.load(sp) as ss:
                    for key,expected in [('H',h[i:i+1]),('B',b[i:i+1])]:np.testing.assert_array_equal(ss[key],expected)
                    assert ss['valid'].item()==bool(k) and abs(ss['clock'][0,1]-t[i].item())<1e-6
                    if k:
                        np.testing.assert_array_equal(ss['old_B'][0],b[ix[k-1]])
                        np.testing.assert_array_equal(ss['old_R'][0],y[ix[k-1]]-b[ix[k-1]])
                        np.testing.assert_array_equal(ss['H'][0],y[ix[k-1],-1])
                    else:assert not np.any(ss['old_R']) and not np.any(ss['old_B'])
                np.testing.assert_array_equal(np.load(sd/(str(k)+'-label.npy'))[0],y[i])
                counts['clock_snapshots']+=1
                refrow=gold[(gold.start==200*k)&(gold.arm==('map' if frozen['map']=='mixed' else 'prior_map'))&(gold.lag==min(k,1))].iloc[0]
                ref=parent_fields[refrow.offset]
                for r in sub.itertuples():
                    v=pred[r.offset];assert r.issued==hashes[r.offset] and r.labels_before==200*k
                    if r.arm in BASE:
                        tag={'map':refrow.arm,'mapOther':'prior_map' if frozen['map']=='mixed' else 'map',
                             'GF':'GF' if frozen['GF']=='mixed' else 'prior_GF'}.get(r.arm,r.arm)
                        lag=min(k,1) if r.arm in ('map','mapOther','GF') else 0
                        archive=gold[(gold.start==200*k)&(gold.arm==tag)&(gold.lag==lag)].iloc[0]
                        assert r.issued==archive.issued;counts['prior_exact']+=1
                    if r.arm=='matched' and k:
                        assert r.source==lib[name]['donor']['file'] and lib[name]['donor']['source']!='assessment'
                    if r.arm in ('Dmean','Dfull','compact'):assert part[r.Index,0,:,PARTS.index('delta_mean')].max()<1e-13
                    if phase=='A1':
                        mode=r.arm[7:];n=k if mode!='head' else max(k-1,0)
                        assert r.steps_before==n and r.steps_after==n+int(mode!='head' or k>0)
                        assert r.trainable=={'state':64,'head':273933,'both':273997}[mode]
                        p=CACHE/'adaptive'/role/str(seed)/name/r.arm/(str(k)+'.pt')
                        assert w.digest(p)==r.adaptive_snapshot
                        if k==0:assert r.issued==refrow.issued
                        counts['updates']+=int(r.updated)
                    for j in (0,(13*r.Index+seed)%200,199):
                        def at(x,k):return x[k//20,:,k%20].astype('f8') if k>=0 else h[i,:,-1].astype('f8')
                        e=at(y[i],j)-at(v,j);e0=at(y[i],j)-at(ref,j)
                        prev=at(y[i],j-1)-at(v,j-1)
                        vals=np.stack([(e**2).mean((-1,-2)),(e0**2).mean((-1,-2)),((e-prev)**2).mean((-1,-2))],-1)
                        np.testing.assert_allclose(lead[r.Index,:,j],vals,rtol=1e-9,atol=2e-13)
                    if seed==42 and k==3 and r.arm in ('map','Dfull','constant','online_state'):
                        independent(v,b[i],ref,y[i],part[r.Index],freq[r.Index]);counts['numpy_fft_decompositions']+=1
                    counts['records']+=1
    w.save_json(OUT/(phase+'-'+role+'-audit.json'),counts);print(phase,role,counts,flush=True)


if __name__=='__main__':
    w.setup();fits()
    for role in sys.argv[2:]:verify(role,sys.argv[1])
