"""Verify complete issued records, chronology, physical reductions and state transfer."""
import hashlib,sys
import numpy as np
import pandas as pd
import torch
from research.window_transfer.verify import fieldhash
from .core import *
from .score import BASE,FIXED,ADAM,MODE,state_hash
from .panels import stream
from .fixed import Grid
from .train import restore
from .score import delta_field


def fits():
    lock=w.read_json(OUT/'freeze.json');learn=w.read_json(OUT/'learned.json')
    assert w.digest(OUT/'registry.json')==lock['registry'] and w.digest(OUT/'learned.json')==lock['learned']
    receipts=[]
    for path in sorted((OUT/'fits').glob('*/*/fit.json')):
        rec=w.read_json(path);rng=np.random.default_rng(rec['seed']);n=rec['pairs']
        assert rec['backwards']==int(np.ceil(n/8))*36 and n==119 and rec['selected']==np.argmin([r['validation'] for r in rec['curve']])
        assert rec['sha']==w.digest(path.parent/'best.pt') and rec['first_grad']>0
        for e in rec['curve'][1:]:assert e['order']==hashlib.sha256(rng.permutation(n).tobytes()).hexdigest()
        receipts.append(dict(arm=rec['arm'],rank=rec['rank'],seed=rec['seed'],params=rec['params'],selected=rec['selected'],
                         episodes=36*n,condition_exposures=72*n,support_labels=36*n,query_labels=36*n,
                         inner_solves=36*n*(2 if rec['arm']=='ordinary' else 1),backwards=rec['backwards'],
                         seconds=sum(q['seconds'] for q in rec['curve']),validation=rec['validation']))
    assert len(receipts)==11
    pd.DataFrame(receipts).to_csv(OUT/'fits.csv',index=False)


def run(role,extra=False):
    (h,b,y),ids,_,times=stream(role);h,b,y=[x.cpu().numpy() for x in (h,b,y)]
    mode='optimization' if extra else 'scores';sink='optimization' if extra else 'issued'
    reg=w.read_json(OUT/'registry.json')['pairs'];pcount=prior=0;peak=0.;sampled=0
    donors=pd.read_csv(OUT/'donor-states.csv.gz');first=[];replays=[]
    for s in SEEDS:
        for name in dict.fromkeys(r[0] for r in ids):
            root=OUT/mode/role/str(s);meta=pd.read_csv(root/(name+'.csv.gz'))
            with np.load(root/(name+'.npz')) as file:part=file['parts'];lead=file['lead'];freq=file['spectrum']
            raw=np.memmap(CACHE/sink/role/str(s)/(name+'.f32'),dtype='f4',mode='r').reshape(-1,10,2,20,32,64)
            hashes=[fieldhash(v) for v in raw];assert set(meta.offset)==set(range(len(raw)))
            main=meta if not extra else pd.read_csv(OUT/'scores'/role/str(s)/(name+'.csv.gz'))
            main_field=raw if not extra else np.memmap(CACHE/'issued'/role/str(s)/(name+'.f32'),dtype='f4',mode='r').reshape(-1,10,2,20,32,64)
            arc={}
            if role!='confirm' and not extra:
                for phase in ('A0','A1'):
                    q=pd.read_csv(fc.OUT/'scores'/phase/role/str(s)/(name+'.csv.gz'))
                    arc.update({(v.k,v.arm):(v.issued,v.offset) for v in q.itertuples()})
                archived=np.memmap(fc.CACHE/'issued'/'A1'/role/str(s)/(name+'.f32'),mode='r',dtype='f4').reshape(-1,10,2,20,32,64)
            np.testing.assert_allclose(part[...,10]+part[...,11],part[...,13]-part[...,12],atol=3e-12,rtol=1e-8)
            np.testing.assert_allclose(freq.sum(-1),part[:,0,:,12],atol=3e-12,rtol=1e-8)
            indices=[i for i,r in enumerate(ids) if r[0]==name]
            after={}
            for k,i in enumerate(indices):
                sub=meta[meta.k==k];m=main[main.k==k].set_index('arm')
                required={'adamQuad1','adamQuad64'} if extra else set(BASE+FIXED+ADAM+tuple(MODE))
                assert len(indices)==4 and set(sub.arm)==required and len(sub)==len(required)
                p=CACHE/'conditions'/role/name/(str(k)+'.npz')
                assert set(sub.snapshot)=={w.digest(p)}
                with np.load(p) as f:
                    hh,bb=f['H'][0],f['B'][0]
                    np.testing.assert_array_equal(hh,h[i]);np.testing.assert_array_equal(bb,b[i])
                    assert f['valid'].item()==bool(k) and abs(f['clock'][0,1]-times[i].item())<1e-6
                    if k:
                        np.testing.assert_array_equal(f['old_B'][0],b[indices[k-1]])
                        np.testing.assert_array_equal(f['old_R'][0],y[indices[k-1]]-b[indices[k-1]])
                        np.testing.assert_array_equal(hh,y[indices[k-1],-1])
                    else:
                        assert not f['old_R'].any() and not f['old_B'].any()
                        if s==42:first.append(fieldhash(hh))
                np.testing.assert_array_equal(np.load(p.with_name(str(k)+'-label.npy'))[0],y[i])
                ref=main_field[m.loc['map','offset']]
                for row in sub.itertuples():
                    z=raw[row.offset];assert hashes[row.offset]==row.issued and row.labels_before==200*k
                    assert abs(row.issue-times[i].item())<1e-6
                    if k==0 and row.arm not in BASE or row.arm=='noUpdate':assert row.issued==m.loc['map','issued']
                    if arc and row.arm in BASE+('adam','head'):
                        tag={'adam':'online_state','head':'online_head'}.get(row.arm,row.arm)
                        oldhash,offset=arc[k,tag]
                        exact=row.issued==oldhash;prior+=int(exact)
                        if row.arm in BASE:assert exact
                        else:
                            previous=archived[offset];assert fieldhash(previous)==oldhash
                            difference=z.astype('f8')-previous
                            prev_mse=np.square(previous.astype('f8')-y[i]).mean()
                            replays.append(dict(file=name,cohort=row.cohort,seed=s,k=k,arm=row.arm,exact=exact,
                                 published=oldhash,reissued=row.issued,peak=np.abs(difference).max(),
                                 rms=np.sqrt(np.square(difference).mean()),archived_mse=prev_mse,
                                 reissued_mse=part[row.Index,0,:,12].mean(),map_mse=part[row.Index,0,:,13].mean()))
                    if row.arm in after:assert after[row.arm]==row.state_before
                    if isinstance(row.state_after,str):after[row.arm]=row.state_after
                    if row.arm not in BASE:
                        n=0 if row.arm=='noUpdate' else max(0,k-1) if row.arm in ('head','adamSkip','crossSkip','gridSkip') else k
                        assert row.updates_before==n
                    if row.arm=='crossDonor' and k:
                        donor=reg[name]['donor'];key=donor['group']+'-'+donor['file']
                        d=donors[(donors.file==key)&(donors.seed==s)&(donors.source_k==k-1)].iloc[0]
                        assert row.donor==key and row.state_before==d.z and abs(d.reveal-row.issue)<2e-5
                    if row.arm=='adamQuad1':
                        a=main_field[m.loc['adam','offset']];err=np.abs(a-z).max();peak=max(peak,float(err))
                        assert err<2e-6
                    if row.arm=='cgRidge':
                        np.testing.assert_allclose(z,main_field[m.loc['grid','offset']],rtol=5e-7,atol=1e-7)
                    if row.arm=='cg':
                        np.testing.assert_allclose(z,main_field[m.loc['unregularized','offset']],rtol=5e-7,atol=1e-7)
                    for j in [0,(19*row.Index+s)%200,199]:
                        def at(a,l):return a[l//20,:,l%20].astype('f8') if l>=0 else hh[:,-1].astype('f8')
                        e=at(y[i],j)-at(z,j);e0=at(y[i],j)-at(ref,j);prev=at(y[i],j-1)-at(z,j-1)
                        val=np.stack([(e**2).mean((-1,-2)),(e0**2).mean((-1,-2)),((e-prev)**2).mean((-1,-2))],-1)
                        np.testing.assert_allclose(lead[row.Index,:,j],val,atol=2e-13,rtol=1e-8)
                    if k==3 and s==42 and row.arm in ('grid','ordinary','cross','cosa','adamQuad64'):
                        from research.feedback_components.verify import independent
                        independent(z,b[i],ref,y[i],part[row.Index],freq[row.Index]);sampled+=1
                    pcount+=1
    if replays:pd.DataFrame(replays).to_csv(OUT/('replay-'+role+'.csv.gz'),index=False)
    w.save_json(OUT/(mode+'-'+role+'-audit.json'),dict(verified=pcount,prior_exact=prior,adam_equivalence_max=peak,
                 first_fields=first,numpy_spectra=sampled))
    print(mode,role,pcount,'archived exact',prior,flush=True)


if __name__=='__main__':
    w.setup();fits()
    for r in sys.argv[2:]:run(r,sys.argv[1]=='extra')
