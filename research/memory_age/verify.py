"""Independent on-disk field checks, chronological replay and fit-schedule audit."""
import hashlib,sys
import numpy as np
import pandas as pd
import torch
from research.window_transfer.verify import calc,fieldhash
from .common import HERE,OUT,CACHE,ARMS,parent,path
from .panels import stream
from .score import BASE,EXTRA,LEGACY,COMMON,VARYING,Bank
from .lock import check


def training():
    files=parent.data.files('fit')
    k=np.array([s for r in files for s in range(len(parent.data.origins(r['blocks'],200,True)))])
    cycle=np.maximum(1,k);rec=[]
    for seed in parent.SEEDS:
        phase=np.random.default_rng(seed+1000).integers(0,cycle)
        for a in ARMS:
            r=parent.read_json(path(a,seed)/'fit.json')
            rng=np.random.default_rng(seed);total=0
            assert r['train_targets']==len(k) and r['validation']==min(v['validation'] for v in r['curve'])
            assert r['selected']==np.argmin([v['validation'] for v in r['curve']])
            assert r['sha']==parent.digest(path(a,seed)/'best.pt')
            for row in r['curve'][1:]:
                i=rng.permutation(len(k));age=np.where(k,1+(phase+row['epoch']-1)%cycle,0)
                assert row['schedule_hash']==hashlib.sha256(np.stack((i,age[i])).tobytes()).hexdigest()
                assert np.bincount(age).tolist()==row['ages'];total+=len(i)
            rec.append(dict(arm=a,seed=seed,epochs=r['epochs'],selected=r['selected'],validation=r['validation'],
                            params=r['params'],exposures=total,updates=((len(k)+15)//16)*r['epochs'],
                            seconds=sum(s['seconds'] for s in r['curve'][1:])))
    pd.DataFrame(rec).to_csv(OUT/'fit-summary.csv',index=False)


def verify(role):
    check()
    (h,b,y),ids,_,ts=stream(role)
    h,b,y=[x.cpu().numpy() for x in (h,b,y)]
    files=list(dict.fromkeys(r[0] for r in ids));total=0;archived=0
    for seed in parent.SEEDS:
        for name in files:
            root=OUT/'scores'/role/str(seed);p=root/(name+'.csv.gz')
            rows=pd.read_csv(p)
            raw=np.memmap(CACHE/'issued'/role/str(seed)/(name+'.f32'),dtype='f4',mode='r').reshape(-1,10,2,20,32,64)
            which=[i for i,r in enumerate(ids) if r[0]==name]
            assert len(which)==4 and set(rows.offset)==set(range(len(raw)))
            with np.load(p.with_suffix('').with_suffix('.npz')) as offline:
                v=offline['values'];ref=offline['shared']
            parent_rows={}
            if role!='expanded':
                for a in ('always','map','GF','C0','hold','Native','motion'):
                    root0=parent.OUT/('supplement' if a=='map' else 'scores')/role/a
                    prev=pd.read_csv(root0/(str(seed)+'.csv.gz'))
                    parent_rows[a]=prev[prev.file==name].set_index('start')
            hashes=[fieldhash(z) for z in raw]
            hd=[fieldhash(h[i]) for i in which];bd=[fieldhash(b[i]) for i in which]
            rd=[fieldhash(y[i]-b[i]) for i in which]
            for k,i in enumerate(which):
                subset=rows[rows.start==k*200]
                trials={(a,0) for a in BASE}
                for lag in range(1,k+1) if k else [0]:
                    trials.update((a,lag) for a in (*ARMS,*EXTRA))
                    if lag<=1:trials.update((a,lag) for a in LEGACY)
                assert set(zip(subset.arm,subset.lag))==trials and len(subset)==len(trials)
                c=subset[subset.arm=='C0'].iloc[0];base=raw[c.offset]
                if k:assert np.array_equal(h[i],y[which[k-1],-1]) and abs(float(ts[i]-ts[which[k-1]])-4)<2e-5
                for row in subset.itertuples():
                    assert row.issued==hashes[row.offset] and row.H==hd[k] and row.B==bd[k]
                    assert abs(row.issue-float(ts[i]))<1e-6
                    if row.lag:
                        j=k-row.lag
                        assert row.source_R==rd[j] and row.source_B==bd[j] and row.source_start==200*j
                        assert abs(row.source_issue-float(ts[which[j]]))<1e-6
                    else:assert row.source_R==row.source_B=='-' and row.source_start==-1
                    if k==0 and row.arm not in BASE:assert row.issued==c.issued
                    legacy=row.arm[6:] if row.arm in LEGACY else row.arm if row.arm in BASE else None
                    if legacy in parent_rows:
                        assert parent_rows[legacy].loc[k*200,'issued']==row.issued;archived+=1
                    stats=np.empty((2,200,8));stats[...,COMMON]=ref[k];stats[...,VARYING]=v[row.Index]
                    np.testing.assert_allclose(stats[...,2]-stats[...,0],stats[...,3]-stats[...,4],rtol=1e-8,atol=2e-12)
                    for lead in (0,(17*row.Index+seed)%200,199):
                        independent=calc(raw[row.offset],y[i],base,b[i],h[i],lead)
                        np.testing.assert_allclose(stats[:,lead],independent,rtol=2e-10,atol=2e-12)
                    total+=1
    bank=Bank();hh=torch.from_numpy(h[:1]);bb=torch.from_numpy(b[:1])
    bank.begin(hh,bb,float(ts[0]))
    try:bank.args(1)
    except ValueError:pass
    else:raise AssertionError('accepted unrevealed donor')
    try:bank.begin(hh,bb,float(ts[0]))
    except ValueError:pass
    else:raise AssertionError('accepted consecutive issue without revelation')
    parent.save_json(OUT/(role+'-audit.json'),dict(files=len(files),verified=total,archived_exact=archived,
                all_issued_hashes=True,all_donors_checked=True,independent_physical_leads_per_issue=3,
                fourth_lags=[1,2,3],first_H=[fieldhash(h[i]) for i,r in enumerate(ids) if r[2]==0]))
    print(role,'verified',total,'archived exact',archived,flush=True)


if __name__=='__main__':
    parent.setup();training()
    for role in sys.argv[1:]:verify(role)
