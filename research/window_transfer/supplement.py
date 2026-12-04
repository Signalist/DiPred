"""Hold spatial structure fixed to distinguish persistent bias from temporal evolution."""
import sys
import numpy as np
import pandas as pd
from .common import *
from .train import fit,path,Samples
from .score import run_arm,METRICS
from .analyze import BANDS,reduce,geom,pairs
from .verify import calc,fieldhash,mmap


def training():
    tr,va=Samples('fit'),Samples('selection')
    records=[fit('map',s,tr,va) for s in SEEDS]
    save_json(OUT/'map-freeze.json',dict(arm='map',original=digest(OUT/'freeze.json'),
              selection='same previously fixed GF reader, physical loss and stopping rule; no selection on assessed outcomes',
              weights={str((path('map',s)/'best.pt').relative_to(OUT)):r['sha'] for s,r in zip(SEEDS,records)}))


def assess(role):
    lock=read_json(OUT/'map-freeze.json')
    assert lock['original']==digest(OUT/'freeze.json')
    for k,v in lock['weights'].items():assert digest(OUT/k)==v
    src=stream(role);(h,b,y),ids,prev,clock=src
    for seed in SEEDS:
        run_arm(role,src,'map',seed,supplement=True)
        run_arm(role,src,'GF',seed,intervention='spatialmean',supplement=True)
    hh,bb,yy=[x.cpu().numpy() for x in (h,b,y)]
    n=len(ids);rows=[];audit=0
    tags=['map','GF-spatialmean','GF','bias','oldB','always','C0','Native','single','latent','two']
    for tag in tags:
        special=tag in ('map','GF-spatialmean')
        for seed in SEEDS:
            root=OUT/('supplement' if special else 'scores')/role/tag
            m=pd.read_csv(root/(str(seed)+'.csv.gz'));v=np.load(root/(str(seed)+'.npz'))['v']
            if special:
                a=np.memmap(CACHE/'issued-supplement'/role/tag/(str(seed)+'.f32'),dtype='f4',mode='r',shape=(n,N,2,20,32,64))
                base=mmap(role,'C0',seed,n)
                np.testing.assert_allclose(v[...,2]-v[...,0],v[...,3]-v[...,4],atol=2e-10)
                for i,row in enumerate(m.itertuples(index=False)):
                    assert row.issued==fieldhash(a[i]) and row.C0==fieldhash(base[i])
                    assert row.B==fieldhash(bb[i]) and row.H==fieldhash(hh[i])
                    if row.start==0:assert row.issued==row.C0 and row.old_R=='-'
                    else:assert row.old_R==fieldhash(yy[i-1]-bb[i-1]) and row.old_B==fieldhash(bb[i-1])
                    for lead in (0,(17*i+seed)%L,L-1):
                        np.testing.assert_allclose(calc(a[i],yy[i],base[i],bb[i],hh[i],lead),v[i,:,lead],rtol=2e-10,atol=2e-12)
                    audit+=1
            for band,(lo,hi) in BANDS.items():
                a=pd.DataFrame(v[:,:,lo:hi].mean((1,2)),columns=METRICS)
                rows.append(a.assign(arm=tag,seed=seed,file=m.file,group=m.group,round=m['round'],band=band))
    allrows=pd.concat(rows);out=[];summ=[];traj=[]
    for cohort,x in [(role,allrows)]+(list(allrows.groupby('group')) if role=='long' else []):
        for stage,t in [('full',x),('cold',x[x['round']==1]),('second',x[x['round']==2]),('post',x[x['round']>1])]:
            units=reduce(t,['file','arm','seed','band']);traj.append(geom(units).assign(stage=stage,cohort=cohort))
            a=reduce(units,['arm','band','file']);summ.append(geom(reduce(a,['arm','band'])).assign(stage=stage,cohort=cohort))
            for band,g in a.groupby('band'):
                out.extend(dict(cohort=cohort,band=band,stage=stage,**r) for r in pairs(g,tags))
    p=OUT/'supplement'/role
    pd.DataFrame(out).to_csv(p/'paired.csv.gz',index=False);pd.concat(summ).to_csv(p/'summary.csv.gz',index=False)
    pd.concat(traj).to_csv(p/'trajectory-seed.csv.gz',index=False)
    save_json(p/'audit.json',dict(checked_issues=audit,all_hashes=True,independent_spatial_reductions=True))
    print('map',role,'verified',audit,flush=True)


if __name__=='__main__':
    setup()
    for arg in sys.argv[1:]:
        if arg=='train':training()
        else:assess(arg)
