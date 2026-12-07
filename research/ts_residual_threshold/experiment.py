"""Issue all three conditions for each paired draw, persist the fields, then reveal and score."""
import argparse
import csv
import gzip
import math
import numpy as np
import pandas as pd
import torch
from research.residual_mechanism.common import base_model
from research.simpleres_regression.model import delta
from research.revealed_residual_ts.model import noise_seed
from .data import ARCHIVE,HERE,OUT,RESULT,ROLES,SEEDS,Source,configure,digest,fingerprint,groups,load_model,read,save
from .entry import binding,compute_entry,first_window_folder,restore_entry
from .sampler import physical_loss,refine

SLOTS=('z0','low_forecast','fixed_forecast','threshold_correction','threshold_forecast','threshold_history')

def run_id(eps):
    if not math.isfinite(eps) or eps<0:raise ValueError('Require finite nonnegative epsilon')
    return 'eps-'+float(eps).hex().replace('+','p').replace('-','m')+'-'+digest(HERE/'settings.json')[:12]

def issues(folder,model,simple,h,prev,b,files,j,seed,settings,eps,entry_folder=None):
    folder.mkdir(parents=True,exist_ok=True)
    if entry_folder is not None and entry_folder.exists():
        if j != 1:
            raise ValueError('First-window archive supplied for a later window')
        initial_state=restore_entry(entry_folder,model,h,prev,b,binding(h,prev,b,files,seed))
    else:
        initial_state=compute_entry(model,h,prev,b,files,j,seed,settings)
    level,z,fixed,past,low,prep,low_time=initial_state
    with torch.no_grad():
        initial=physical_loss(past,level.target)
    with torch.no_grad():
        core,kind,mu,sd=simple
        static=b+delta(core,kind,h,b,mu,sd)
    ar=np.lib.format.open_memmap(folder/'fields.npy',mode='w+',dtype='float32',shape=(len(SLOTS),*z.shape))
    def put(name,v):ar[SLOTS.index(name)]=v.detach().cpu().numpy()
    put('z0',z);put('fixed_forecast',level.base+fixed);put('low_forecast',level.base+low)
    np.save(folder/'simple.npy',static.cpu().numpy())
    ar.flush()
    committed=set()
    def emit(index,clean,past_at_stop):
        ii=index.tolist()
        if committed.intersection(ii):raise RuntimeError('Duplicate publication')
        for name,value in [('threshold_correction',clean),('threshold_forecast',level.base[index]+clean),
                           ('threshold_history',past_at_stop)]:
            ar[SLOTS.index(name),ii]=value.detach().cpu().numpy()
        ar.flush()
        committed.update(ii)
    with gzip.open(folder/'trace.csv.gz','wt',newline='') as handle:
        log=csv.writer(handle)
        log.writerow(['path','event','accepted_updates','step','physical_history_mse'])
        def trace(event,mask,loss,updates,alpha):
            idx=mask.nonzero(as_tuple=True)[0]
            log.writerows(zip(idx.tolist(),[event]*len(idx),updates[idx].tolist(),[alpha]*len(idx),loss[idx].tolist()))
        rows=refine(level,z,eps,settings['step'],settings['max_updates'],settings['max_backtracks'],emit,trace,initial_readout=(past,low))
    assert committed==set(range(len(z)))
    for i,row in enumerate(rows):
        f=files[i%len(files)];d=i//len(files)
        if math.isfinite(float(initial[i])):
            assert abs(row['initial_history_mse']-float(initial[i]))<1e-12
        assert row['reached']==(row['stop_history_mse']<=eps) or row['status']=='nonfinite_readout'
        row.update(file=f,window=j+1,draw=d,model_seed=seed,noise_seed=noise_seed(f,j,d,seed),
                   prepare_batch_seconds=prep,low_read_batch_seconds=low_time,
                   path_seconds_to_stop=prep+low_time+row['refine_seconds'],epsilon=eps,
                   z0_sha=fingerprint(z[i]),published_sha=fingerprint(torch.from_numpy(ar[4,i])))
        for key in ('initial_history_mse','stop_history_mse'):
            if not math.isfinite(row[key]):row[key]=None
    corrections=torch.from_numpy(np.array(ar[SLOTS.index('threshold_correction')])).to(b)
    four=lambda a: b+a.reshape(4,len(files),*b.shape[1:]).mean(0)
    np.save(folder/'ensembles.npy',torch.stack([four(v) for v in (low,fixed,corrections)]).detach().cpu().numpy())
    save(folder/'issue.json',dict(ensembles_sha=digest(folder/'ensembles.npy'),files=files,window=j+1,epsilon=eps,slots=SLOTS,rows=rows,
         archive_sha=digest(folder/'fields.npy'),simple_sha=digest(folder/'simple.npy'),trace_sha=digest(folder/'trace.csv.gz'),
         history=[fingerprint(v) for v in h],previous_raw=[fingerprint(v) for v in prev],current_raw=[fingerprint(v) for v in b]))

def checked(folder,eps):
    receipt=read(folder/'issue.json')
    if receipt['epsilon']!=eps:raise ValueError('Threshold changed')
    for path,key in [('fields.npy','archive_sha'),('simple.npy','simple_sha'),('ensembles.npy','ensembles_sha'),('trace.csv.gz','trace_sha')]:
        if digest(folder/path)!=receipt[key]:raise ValueError(f'Damaged publication: {folder/path}')
    return receipt

def score(folder,receipt,y,b1,b,origin,role):
    fields=np.load(folder/'fields.npy',mmap_mode='r')
    simple=np.load(folder/'simple.npy',mmap_mode='r')
    n=len(y)
    truth=y.cpu().numpy().astype('d')
    def errors(p):
        e=(p.astype('d')-truth).reshape(-1,2,20,32,64)
        return (e*e).mean(axis=(2,3,4))
    def stats(arr):
        return np.stack([errors(draw) for draw in arr])
    dims=(4,n,2,20,32,64)
    outputs={name:fields[SLOTS.index(name+'_forecast')].reshape(dims) for name in ('low','fixed','threshold')}
    sc={k:stats(v) for k,v in outputs.items()}
    committed_ensembles=np.load(folder/'ensembles.npy',mmap_mode='r')
    ensemble={k:errors(v) for k,v in zip(('low','fixed','threshold'),committed_ensembles)}
    base_scores={'simple':errors(simple),'b1_published':errors(b1.cpu().numpy()),'raw':errors(b.cpu().numpy())}
    def add(row,k,v):
        row[k+'_u']=float(v[0]);row[k+'_v']=float(v[1]);row[k+'_mse']=float(v.mean())
    sample_rows=[];windows=[]
    for i,r in enumerate(receipt['rows']):
        case=i%n;draw=i//n
        row=dict(r,role=role,history_start=origin+20*(r['window']-1),
                 forecast_start=origin+20*r['window'])
        for k,v in sc.items():add(row,k,v[draw,case])
        for k,v in base_scores.items():add(row,k,v[case])
        row['outcome_low']=outcome(row['reached'],row['threshold_mse'],row['low_mse'])
        row['outcome_fixed']=outcome(row['reached'],row['threshold_mse'],row['fixed_mse'])
        sample_rows.append(row)
    for i,file in enumerate(receipt['files']):
        draws=sample_rows[i::n]
        assert len(draws)==4
        row=dict(file=file,window=receipt['window'],model_seed=draws[0]['model_seed'],role=role,
                 reached_draws=sum(v['reached'] for v in draws),all_four=all(v['reached'] for v in draws))
        for k,v in ensemble.items():add(row,k,v[i])
        for k,v in base_scores.items():add(row,k,v[i])
        for k in ('low','fixed'):row['outcome_'+k]=outcome(row['all_four'],row['threshold_mse'],row[k+'_mse'])
        windows.append(row)
    return sample_rows,windows

def outcome(hit,score,control):
    if not hit:return 'not_reached'
    if not math.isfinite(score) or not math.isfinite(control):return 'reached_nonfinite_score'
    return 'reached_improved' if score<control else 'reached_not_improved'

def run(role,seed,eps):
    configure();tag=run_id(eps)
    settings=read(HERE/'settings.json')
    for p,sha in settings['old'].items():
        if digest(OUT/p)!=sha:raise ValueError(p)
    root=ARCHIVE/tag/role/str(seed);out=RESULT/tag
    out.mkdir(parents=True,exist_ok=True)
    m=load_model(seed);simple=base_model(seed)
    simple[0].eval().requires_grad_(False)
    samples=[];windows=[];receipts=[]
    for group,(origin,n,files) in enumerate(groups(role)):
        with Source(role,seed).open(files) as src:
            previous=src.issued(0,'raw')
            h=src.observed(origin+20)
            for j in range(1,n):
                src.history(h,j,origin);base=src.issued(j,'raw')
                folder=root/str(group)/str(j+1)
                if not (folder/'issue.json').exists():
                    entry_folder=first_window_folder(role,seed,group) if j==1 else None
                    issues(folder,m,simple,h,previous,base,files,j,seed,settings,eps,entry_folder)
                issued=checked(folder,eps)
                assert issued['files']==files and issued['window']==j+1
                assert issued['history']==[fingerprint(v) for v in h] and issued['previous_raw']==[fingerprint(v) for v in previous]
                assert issued['current_raw']==[fingerprint(v) for v in base]
                # Score only after the per-draw publications and trace have been sealed.
                y=src.observed(origin+20*(j+1))
                sr,wr=score(folder,issued,y,src.issued(j,'b1'),base,origin,role)
                samples.extend(sr);windows.extend(wr)
                receipts.append(dict(role=role,seed=seed,group=group,window=j+1,folder=str(folder.relative_to(ARCHIVE)),
                                     issue_sha=digest(folder/'issue.json'),archive_sha=issued['archive_sha'],trace_sha=issued['trace_sha'],
                                     target_sha=fingerprint(y)))
                h,previous=y,base
        print(role,seed,files,len(samples),flush=True)
    for name,items in [('draws',samples),('ensembles',windows),('receipts',receipts)]:
        pd.DataFrame(items).to_csv(out/f'{role}-{seed}-{name}.csv.gz',index=False)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--epsilon',type=float,required=True,help='Absolute mean-squared physical velocity across u/v, 20 frames and all grid points.')
    ap.add_argument('--roles',nargs='+',choices=ROLES,default=ROLES)
    ap.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    a=ap.parse_args()
    for role in a.roles:
        for seed in a.seeds:run(role,seed,a.epsilon)
