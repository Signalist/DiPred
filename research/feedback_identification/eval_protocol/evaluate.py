"""Physical-field verifier. The training iterator supplies only mature support and query inputs."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from streams import HERE,ROOT,OUT,MANIFEST,issues,truth,sha
sys.path.insert(0,str(HERE.parent/'candidates'))
import adapter

SEEDS = (42,7,109)
def protocol_hash():
    return sha(b''.join(p.name.encode()+p.read_bytes() for p in sorted(HERE.iterdir()) if p.is_file()))

def destination(stage):
    commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    key = sha(json.dumps([commit,sha(Path(adapter.__file__).read_bytes()),protocol_hash(),
                          SEEDS,stage],sort_keys=True).encode())
    return ROOT/'.cache/feedback-runs'/key

def collect(seed):
    stats = []
    for row in MANIFEST['files']:
        if row['stage'] not in ('train','inner'):
            continue
        for k,h,prev,ref,_,_ in issues(row,seed):
            delta = adapter.proposal(h,prev,ref)-ref
            err = truth(row,k)-ref
            cross = (delta*err).mean((0,2),dtype='d')
            energy = np.square(delta).mean((0,2),dtype='d')
            stats.append((row['stage'],row['domain'],row['name'],int(k>0),cross,energy,np.square(err).mean(dtype='d')))
    return stats

def train(seed,folder):
    if getattr(adapter,'identity',False):
        return np.zeros((2,2)),[]
    stats = collect(seed)
    rng = np.random.default_rng(seed)
    def files(stage):
        names = sorted({(d,n) for s,d,n,*_ in stats if s==stage})
        data=[]
        for domain,name in names:
            subset=[r for r in stats if r[:3]==(stage,domain,name)]
            # Each file contributes its mean loss. Each domain contributes a ratio of mean losses.
            denom=np.mean([np.mean([r[-1] for r in stats if r[:3]==(stage,domain,n)])
                           for d,n in names if d==domain])
            w=1/(len(subset)*sum(d==domain for d,n in names)*denom)
            ab=np.zeros((2,2,2))
            for _,_,_,warm,c,g,_ in subset:
                ab[warm,0]+=w*c
                ab[warm,1]+=w*g
            data.append(ab)
        return np.stack(data)
    training,inner = files('train'),files('inner').sum(0)
    full=training.sum(0)
    optimum=np.divide(full[:,0],full[:,1],out=np.zeros((2,2)),where=full[:,1]>0).clip(0,1)
    weights=np.zeros((2,2));curve=[];best=np.inf;selected=None
    for epoch in range(1,33):
        # Stochastic incremental gradients on full permutations, followed by exact convex solution.
        for idx in rng.permutation(len(training)):
            xy,xx=training[idx,:,0],training[idx,:,1]
            weights=np.clip(weights+.5*(xy-xx*weights)/np.maximum(full[:,1],1e-14),0,1)
        if epoch==32:
            weights=optimum
        loss=np.sum(inner[:,1]*weights**2-2*inner[:,0]*weights)
        curve.append(dict(epoch=epoch,updates=epoch*len(training),exposures=epoch*sum(s[0]=='train' for s in stats),
                          inner_excess=float(loss),weights=weights.tolist()))
        if loss<best:
            best=loss;selected=weights.copy()
    return selected,curve

def metrics(z,y,ref):
    e=z.astype('d')-y
    old=ref.astype('d')-y
    lead=np.square(e).mean(2)
    baseline=np.square(old).mean(2)
    mean=np.square(e.mean(0)).mean(1)
    var=np.square(e-e.mean(0)).mean((0,2))
    internal=np.square(np.diff(e,axis=0)).mean((0,2))
    delta=z.astype('d')-ref
    motion=delta-delta.mean(0)
    target=-old+old.mean(0)
    align=(motion*target).mean((0,2))
    power=np.square(motion).mean((0,2))
    assert np.allclose(mean+var,lead.mean(0),rtol=1e-10,atol=1e-18)
    return lead,baseline,mean,var,internal,align,power

def summary(rows):
    d=pd.DataFrame(rows)
    per=d.groupby(['domain','name','seed'])[['mse','base','first','base_first','proxy']].mean()
    domain=per.groupby('domain').mean()
    ratios=domain.mse/domain.base
    return dict(score=float(ratios.mean()),causal_ok=True,worst_domain_ratio=float(ratios.max()),
                worst_boundary_ratio=float((domain['first']/domain.base_first).max()),
                proxy_score=float((domain.proxy/domain.base).mean()),domains=ratios.to_dict(),physical_issues=len(d)//2)

@lru_cache(maxsize=1)
def archived_reference(role,name,seed):
    prefix=OUT/'scores'/role/str(seed)
    table=pd.read_csv(prefix/(name+'.csv.gz'))
    with np.load(prefix/(name+'.npz')) as archive:
        return archive['lead'][table.arm=='prior',:,:,0]


def evaluate(stage,source=None,mode='selected'):
    start=time.perf_counter()
    dest=destination(stage+'-'+mode)
    dest.mkdir(parents=True,exist_ok=True)
    rows=[];leads=[];base_leads=[];receipts=[];checkpoints={}
    for seed in SEEDS:
        if source:
            saved=json.loads((Path(source)/'models.json').read_text())[str(seed)]
            weights=np.array(saved['weights']);curve=saved['curve']
        else:
            weights,curve=train(seed,dest)
        if not np.isfinite(weights).all() or weights.shape!=(2,2):
            raise ValueError('invalid mixing weights')
        checkpoints[seed]=dict(weights=weights.tolist(),curve=curve)
        short=np.array(curve[0]['weights']) if curve else weights
        for row in MANIFEST['files']:
            if row['stage']!=stage:
                continue
            f=dest/(str(seed)+'-'+row['role']+'-'+row['name']+'.f32')
            with f.open('wb') as sink:
                for k,h,prev,ref,rec,_ in issues(row,seed):
                    proposal=adapter.proposal(h,prev,ref)
                    if mode=='no_B':
                        z=np.broadcast_to(proposal,ref.shape).astype('f4')
                    else:
                        z=(ref+weights[int(k>0),:,None]*(proposal-ref)).astype('f4')
                    assert z.shape==ref.shape and np.isfinite(z).all()
                    offset=sink.tell();sink.write(z.tobytes());sink.flush()
                    # Score only issued bytes. No label enters the proposal or mixture estimator at issue.
                    z=np.memmap(f,dtype='f4',mode='r',offset=offset,shape=z.shape)
                    y=truth(row,k)
                    l,b,m,v,i,a,p=metrics(z,y,ref)
                    np.testing.assert_allclose(b.T,archived_reference(row['role'],row['name'],seed)[k],rtol=5e-6,atol=1e-14)
                    proxy=np.square(ref+short[int(k>0),:,None]*(proposal-ref)-y).mean()
                    leads.append(l.T);base_leads.append(b.T)
                    receipts.append(dict(seed=seed,file=row['name'],k=k,offset=offset,snapshot=rec.snapshot,
                                         ref=rec.issued,issued=sha(z.tobytes()),labels_before=rec.labels_before))
                    for ch in range(2):
                        rows.append(dict(domain=row['domain'],name=row['name'],role=row['role'],seed=seed,k=k,ch=ch,
                                         mse=l[:,ch].mean(),base=b[:,ch].mean(),first=l[0,ch],base_first=b[0,ch],
                                         mean=m[ch],fluct=v[ch],internal=i[ch],alignment=a[ch],energy=p[ch],proxy=proxy))
    pd.DataFrame(rows).to_csv(dest/'scores.csv.gz',index=False)
    pd.DataFrame(receipts).to_csv(dest/'receipts.csv.gz',index=False)
    np.savez_compressed(dest/'lead.npz',mse=leads,reference=base_leads)
    (dest/'models.json').write_text(json.dumps(checkpoints))
    result=summary(rows)
    result.update(seconds=time.perf_counter()-start,model_sha=sha((dest/'models.json').read_bytes()),
                  protocol=protocol_hash(),stage=stage,path=str(dest))
    (dest/'result.json').write_text(json.dumps(result,indent=2))
    return result

def guard():
    dest=destination('explore-selected')
    result=json.loads((dest/'result.json').read_text())
    data=pd.read_csv(dest/'scores.csv.gz')
    raw=np.load(dest/'lead.npz')
    receipts=pd.read_csv(dest/'receipts.csv.gz')
    assert result['protocol']==protocol_hash() and result['model_sha']==sha((dest/'models.json').read_bytes())
    for p,h in MANIFEST['dependencies'].items():
        assert sha((ROOT/'research'/p).read_bytes())==h
    assert set(data.name)=={r['name'] for r in MANIFEST['files'] if r['stage']=='explore'}
    assert set(data.seed)==set(SEEDS) and np.all(receipts.labels_before==receipts.k*200)
    np.testing.assert_allclose(data.mse,raw['mse'].mean(-1).reshape(-1),rtol=1e-9)
    np.testing.assert_allclose(data.base,raw['reference'].mean(-1).reshape(-1),rtol=1e-9)
    np.testing.assert_allclose(data.mse,data['mean']+data.fluct,rtol=1e-9)
    recomputed=summary(data)
    assert np.isclose(result['score'],recomputed['score']) and result['seconds']<=900
    assert recomputed['worst_domain_ratio']<=1.02 and recomputed['worst_boundary_ratio']<=1.05
    return dict(passed=True,score=result['score'])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['explore','confirm','final','guard'])
    ap.add_argument('--source');ap.add_argument('--mode',choices=['selected','no_B'],default='selected')
    args=ap.parse_args()
    if args.stage in ('confirm','final') and not args.source:
        ap.error('frozen checkpoint required')
    print(json.dumps(guard() if args.stage=='guard' else evaluate(args.stage,args.source,args.mode)),flush=True)

