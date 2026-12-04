"""Independent checks on published epochs, cached trajectories and issue records."""
import hashlib,sys,inspect
import numpy as np
import pandas as pd
import torch
from PIL import Image
from .data import CFG,OUT,CACHE,DEVICE,files,setup,read_json,save_json,digest,array_hash,get
from .train import delta
from .evaluate import restore,basepath
from .online import Stream


def receipts():
    rows=[]
    for path in OUT.rglob('fit.json'):
        r=read_json(path);n=r['n'];rng=np.random.default_rng(r['seed'])
        for hashed in r['orders']:
            order=rng.permutation(n)
            assert len(np.unique(order))==n and hashlib.sha256(order.tobytes()).hexdigest()==hashed
        assert r['epochs']==len(r['orders']) and r['exposures']==n*r['epochs']
        assert r['mse']==min(row['validation'] for row in r['curve'])
        for tag in ('best','short'):assert digest(path.parent/(tag+'.pt'))==r[tag]
        rows.append(dict(path=str(path.parent.relative_to(OUT)),**{k:r[k] for k in ('L','arm','width','mode','parameters','lr','n','files','seed','epochs','exposures','coverage','updates','seconds','peak_memory','selected','stop')}))
    pd.DataFrame(rows).to_csv(OUT/'training.csv',index=False)
    curves=[]
    for row in rows:
        c=read_json(OUT/row['path']/'fit.json')['curve']
        curves.extend(dict(path=row['path'],**r) for r in c)
    pd.DataFrame(curves).to_csv(OUT/'curves.csv.gz',index=False)
    for role in ('fit','selection','assessment','external'):
        for r in files(role):
            p=CACHE/(r['file']+'.pt');assert digest(p)==r['sha']
            x,b=torch.load(p,map_location='cpu')
            for case in r['origins']:
                k=case['k']
                assert case['h']==array_hash(x[k]) and case['b']==array_hash(b[k])
                assert abs(case['dt']-.02)<1e-5 and len(b[k])*20==case['length']
    sets=[{r['fingerprint'] for r in files(role)} for role in ('fit','selection','assessment','external')]
    assert all(sets[i].isdisjoint(s) for i in range(len(sets)) for s in sets[i+1:])
    save_json(OUT/'coverage-audit.json',dict(fits=len(rows),roles=['fit','selection','assessment','external']))


def issued(suite,role):
    root=OUT/suite/role
    maxerr=0;count=0
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit()):
        l=int(folder.name);n=l//20
        for p in folder.glob('*/*.npz'):
            arm=p.parent.name;seed=p.stem
            log=pd.read_csv(p.parent/(seed+'.csv.gz'));metrics=np.load(p)['v']
            assert np.isfinite(metrics).all() and metrics.shape==(len(log),2,l,4)
            base_path=CACHE/'issued'/suite/role/str(l)
            def mmap(tag):
                return np.memmap(base_path/tag/(seed+'.f32'),dtype='f4',mode='r',shape=(len(log),n,2,20,32,64))
            pred=mmap(arm.replace('-instant','-issued'))
            own=mmap(arm.replace('-instant','-inherited')) if arm.endswith('-instant') else None
            for name,group in log.groupby('file',sort=False):
                x,b=bulk[name] if name in bulk else (None,None)
                if x is None:
                    x,b=torch.load(CACHE/(name+'.pt'),map_location='cpu')
                    if role=="external" and suite=="online":b.update(torch.load(CACHE/"external-stream"/(name+".pt")))
                    bulk[name]=(x,b)
                for i,row in group.iterrows():
                    k=int(row.start)//20
                    ref=b[k][:n].numpy() if own is None else own[i]
                    z=pred[i]
                    assert hashlib.sha256(ref).hexdigest()==row.b and hashlib.sha256(z).hexdigest()==row.issued
                    if suite=='online':
                        assert row.h==array_hash(x[k]) and row.start==row.k*l and row.seen_frames==row.start
                        assert row.revealed_frames==row.start+l
                        assert row.updates_after-row.updates_at_issue==int(arm.endswith('A1'))
                        assert row.updates_at_issue==row.k*int(arm.endswith('A1'))
                        assert row.label==array_hash(x[k+1:k+n+1]-b[k][:n])
                        if int(row.source)>=0:
                            assert int(row.source)==row.k-1
                            r_prev=x[k-n+1:k+1]-b[k-n][:n]
                            expected=torch.zeros_like(r_prev) if role=='zero-residual' else r_prev
                            assert row.old_b==array_hash(b[k-n][:n]) and row.old_r==array_hash(expected)
                        if not row.k:assert int(row.source)==-1
                    # float64 spatial reductions, deterministic spot lead per window plus endpoints.
                    for j in set([0,l-1,(i*17)%l]):
                        d=z[j//20,:,j%20].astype('f8')-ref[j//20,:,j%20]
                        r=x[k+1+j//20,:,j%20].numpy().astype('f8')-ref[j//20,:,j%20]
                        v=np.stack([(r*r).mean((1,2)),((r-d)**2).mean((1,2)),2*(r*d).mean((1,2)),(d*d).mean((1,2))],-1)
                        np.testing.assert_allclose(v,metrics[i,:,j],rtol=1e-9,atol=1e-13)
                    count+=1
            np.testing.assert_allclose(metrics[...,0]-metrics[...,1],metrics[...,2]-metrics[...,3],atol=1e-12)
        if suite=='closed':
            for kind in ('direct','old'):
                for seed in CFG['seeds']:
                    def net(tag):
                        v=np.load(folder/(kind+'-'+tag)/(str(seed)+'.npz'))['v']
                        return v[...,0]-v[...,1]
                    diff=net('issued')-net('inherited')-net('instant')
                    maxerr=max(maxerr,float(abs(diff).max()))
            assert maxerr<1e-12
    for p in (root/'figures').glob('*-*.png'):assert Image.open(p).size==(1600,640)
    save_json(root/'audit.json',dict(forecasts=count,all_issued_hashes=True,all_lead_identity=True,
          independent_reduction='first, last, rotating lead on every physical forecast',closed_identity_error=maxerr))


def state_digest(net):
    h=hashlib.sha256()
    for v in net.state_dict().values():h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def causal():
    results=[]
    for l in read_json(OUT/'selection.json')['C']:
        (h,b,y),ids,_=get('selection',l,True)
        for arm in ('direct0','direct1','single1','dy1'):
            s=Stream(restore(OUT/'C'/str(l)/arm/'42'),arm.endswith('1'),1e-5)
            def run(swap):
                s.reset();assert s.k==s.steps==0 and s.mem is s.replay is None and not s.opt.state
                init=state_digest(s.net);z=s.predict(h[:1],b[:1]);snapshot=s.pending
                if s.memory:assert not snapshot[-1].any()
                s.reveal(y[:1]+swap)
                assert s.replay[0] is snapshot
                return init,z.clone(),state_digest(s.net)
            a,z,post=run(0);a2,z2,post2=run(.007)
            assert a==a2 and torch.equal(z,z2) and post!=post2
            results.append(dict(L=l,arm=arm,prefix_equal=True,after_update_changed=True))
    assert list(inspect.signature(Stream.predict).parameters)==['self','h','b']
    # All physical leads of the direct blockwise path agree with online prefixes
    # to mixed-precision kernel accuracy. No future data enters the prefix.
    for l in CFG['lengths']:
        (h,b,y),_,_=get('selection',l)
        net=restore(basepath(l,'direct')/'42')
        with torch.no_grad():
            a=delta(net,h[:1],b[:1]);chunks=torch.cat([delta(net,h[:1],b[:1,:j+1])[:,-1:] for j in range(l//20)],1)
        discrepancy=float((chunks-a).square().mean().sqrt()/((y[:1]-b[:1]).square().mean().sqrt()))
        assert discrepancy<.005
        results.append(dict(L=l,prefix_discrepancy_in_residual_rms=discrepancy))
    save_json(OUT/'causality.json',dict(checks=results))


if __name__=='__main__':
    setup();bulk={}
    if sys.argv[1]=='receipts':receipts()
    elif sys.argv[1]=='causal':causal()
    else:issued(sys.argv[1],sys.argv[2])
