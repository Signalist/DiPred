"""Frozen cohort comparison, trajectory bootstrap and causal history interventions."""
from collections import defaultdict
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from research.corrector_boundary_access.model import design as endpoint
from research.corrector_cross_window_spacetime import data as loader
from research.corrector_cross_window_spacetime.scoring import paired
from research.corrector_cross_window_spacetime.weights import load_archived
from research.corrector_incremental_structure.teachers import full_teacher
from research.corrector_residual_feedback.data import guard
from research.corrector_residual_feedback.model import base, predict
from research.corrector_simple_baseline import model as simple
from research.corrector_spacetime_validation.expansion import period_data
from research.corrector_transfer_diagnosis.evaluate import independent_score
from . import modes, spectral, structure
from .common import (OUT, ROOT, LAST, PRIOR, CACHE, atomic_json, certify, development, groups, read_csv, read_json,
                     reuse, save_csv, sha, study, subset)
from .selection import family, get_output
from .training import archive, design


def main_data(s):
    old,ext=development(s)
    yield 'development',old
    yield 'development_extended',ext
    del ext
    held=s.historical()
    yield 'historical_test',held
    reuse('period_native')
    continuous,trace=period_data(s,held)
    yield 'period',continuous
    yield 'period_new',subset(continuous,[i for i,c in enumerate(continuous.cases) if c['beyond_prior_window']])
    rows=[dict(file=c['file'],re=c['re'],start=t) for c in read_json(OUT/'later_plan.json') for t in c['starts']]
    extra=loader.assemble(s,rows,continuous,'period_extended')
    yield 'period_extended',extra
    unique=SimpleNamespace(cases=continuous.cases+extra.cases,**{k:torch.cat((getattr(continuous,k),getattr(extra,k))) for k in ('p','x','previous_p','previous_x','y')})
    assert len({(c['file'],c['start']) for c in unique.cases})==len(unique.cases)==264
    atomic_json(OUT/'historical_provenance.json',dict(period=trace,unique_windows=264,unique_tracks=len(groups(unique.cases))))
    yield 'historical_unique',unique


def measures(m):
    mse,n,c,u,g=map(float,m)
    assert abs(n-mse-g)<1e-13
    return dict(mse=mse,native_mse=n,C=c,U=u,G=g,alignment=c/max((n*u)**.5,1e-30),
                amplitude_ratio=(u/max(n,1e-30))**.5,native_pct=100*g/max(n,1e-30))


class Book:
    def __init__(self):
        self.tables=defaultdict(list)
        self.cells={}

    def add(self,scope,arm,data,delta,step,scale,origin):
        values=[]
        for ix in torch.arange(len(data.cases)).split(16):
            p,y,d=(v[ix].double() for v in (data.p,data.y,delta))
            r=y-p
            scalar=lambda t:t.mean((1,3,4))
            n,c,u=scalar(r.square()),scalar(r*d),scalar(d.square())
            a=torch.stack((scalar((p+d-y).square()),n,c,u,2*c-u),-1)
            assert torch.isfinite(a).all() and (a[:,:,1]-a[:,:,0]-a[:,:,4]).abs().amax()<1e-14
            values.append(a.cpu().numpy())
        per=np.concatenate(values)
        dgroups=groups(data.cases)
        arr={f:per[ix].mean(0) for f,ix in dgroups.items()}
        self.cells[scope,arm]={f:a[:,0] for f,a in arr.items()}
        lead=np.stack(list(arr.values())).mean(0)
        info=dict(split=scope,arm=arm,step=step,origin=origin)
        self.tables['scores'].append(dict(info,**measures(lead.mean(0)),windows=len(per),tracks=len(arr)))
        assert abs(self.tables['scores'][-1]['mse']-lead[:,0].mean())<1e-16
        self.tables['leads'].extend(dict(info,lead=t+1,**measures(row)) for t,row in enumerate(lead))
        for f,idx in dgroups.items():
            self.tables['trajectories'].append(dict(info,trajectory=f,re=data.cases[idx[0]]['re'],windows=len(idx),**measures(arr[f].mean(0))))
        blocks=defaultdict(list)
        for i,case in enumerate(data.cases):
            if 'block' in case:
                blocks[case['block']].append(i)
        for block,idx in blocks.items():
            by=groups([data.cases[i] for i in idx])
            self.tables['time_blocks'].append(dict(info,block=block,**measures(np.stack([per[np.array(idx)[j]].mean((0,1)) for j in by.values()]).mean(0))))
        return lead

    def write(self):
        for name,rows in self.tables.items():
            save_csv(name+'.csv',rows)


def baselines(s,data,teacher):
    history=data.x.double()-data.previous_p.double()
    yield 'Native',0,torch.zeros_like(data.p)
    path=ROOT/'results/corrector_simple_baseline'
    cp=read_json(path/'FROZEN.json')['checkpoints']['selected']
    assert sha(path/cp['checkpoint'])==cp['sha256']
    net=simple.network(data.x.device)
    net.load_state_dict(torch.load(path/cp['checkpoint'],weights_only=True,map_location=data.x.device))
    yield 'Simple-2000',cp['step'],simple.physical_residual(net,simple.fields(data,s.norm),read_json(path/'config.json')['physical_residual_rms'])
    yield 'S3',6000,predict(teacher,base(data.x,data.p,s.norm),s.cfg['external_rms'])
    prior=read_json(LAST/'FROZEN.json')
    for arm,label,typ in [('A','A-simple','CR0'),('B','B','R-local')]:
        ref=prior['archived_feedback'][arm]
        path=ROOT/'results/corrector_residual_feedback'/ref['checkpoint']
        assert sha(path)==ref['sha256']
        z=endpoint(data.x,data.p,s.norm,s.scale,typ,history)
        yield label,ref['step'],predict(load_archived(dict(path=str(path.relative_to(ROOT))),data.x.device),z,s.scale)
    for label in ('R-local_MSE','R-endpoint_MSE','R-endpoint_J4'):
        rec=archive(label,6000)
        z=endpoint(data.x,data.p,s.norm,s.scale,label.split('_')[0],history)
        yield label,6000,predict(load_archived(rec,z.device),z,s.scale)


def altered_histories(data,train):
    h=data.x.double()-data.previous_p.double()
    yield 'correct',list(range(len(h))),h
    yield 'zero',list(range(len(h))),torch.zeros_like(h)
    yield 'reverse',list(range(len(h))),h.flip(2)
    masked=h.clone()
    masked[:,:,-2:]=0
    yield 'mask_last2',list(range(len(h))),masked
    options=defaultdict(list)
    for pool,source in ((0,train),(1,data)):
        for i,c in enumerate(source.cases):
            options[c['re']].append((pool,c['file'],c['start'],i))
    ids,donors=[],[]
    for i,c in enumerate(data.cases):
        eligible=[v for v in options[c['re']] if v[1]!=c['file'] and v[2]<=c['start']]
        if eligible:
            which,f,t,j=min(eligible,key=lambda z:(c['start']-z[2],z[0],z[1]))
            source=(train,data)[which]
            assert source.cases[j]['re']==c['re'] and t<=c['start'] and f!=c['file']
            ids.append(i)
            donors.append(source.x[j].double()-source.previous_p[j].double())
    if ids:
        yield 'same_Re_other_track',ids,torch.stack(donors)


def interventions(s,scope,data,train,arm,rec,matrix):
    rows=[]
    correct=get_output(arm,rec,s,data,s.scale,matrix)
    for name,ids,h in altered_histories(data,train):
        view=subset(data,ids)
        pred=correct[ids] if name=='correct' else get_output(arm,rec,s,view,s.scale,matrix,h)
        def per(delta):
            v=(view.p.double()+delta.double()-view.y.double()).square().mean((1,3,4)).cpu().numpy()
            return np.stack([v[j].mean(0) for j in groups(view.cases).values()])
        a,b=per(correct[ids]),per(pred)
        for lead in range(21):
            x,y=(v.mean(1) if lead==0 else v[:,lead-1] for v in (a,b))
            rows.append(dict(split=scope,arm=arm,intervention=name,lead=lead,windows=len(ids),**paired(x,y)))
    return rows


def timer(s,data,recs,matrix):
    view=subset(data,[0])
    h=view.x.double()-view.previous_p.double()
    rows=[]
    for arm,rec in recs.items():
        if arm in (*spectral.METHODS,*modes.METHODS):
            w=torch.load(ROOT/rec['path'],weights_only=True,map_location=view.x.device)
            fn=lambda:family(arm).forward(view.x,view.p,h,arm,w)
            params=rec['real_parameters']
        else:
            net=load_archived(rec,view.x.device)
            fn=lambda:net(design(view,s,s.scale,matrix,arm,h))*s.scale
            params=sum(p.numel() for p in net.parameters())
        for _ in range(3):
            fn()
        times=[]
        for _ in range(20):
            torch.cuda.synchronize()
            tick=perf_counter()
            fn()
            torch.cuda.synchronize()
            times.append(1000*(perf_counter()-tick))
        rows.append(dict(arm=arm,parameters=params,feature_and_head_ms=median(times),p90_ms=float(np.percentile(times,90)),batch=1,repeats=20,device=torch.cuda.get_device_name(),native_cached=True))
    return rows


def archive_tables(book,proof):
    names={'scores','leads','trajectories'}
    _,audit=certify(PRIOR)
    for tab in names:
        path=PRIOR/(tab+'.csv')
        assert sha(path)==audit['files'][path.name]
        for row in read_csv(path):
            if row['policy']!='fixed':
                continue
            if row['split'].startswith('holdout_'):
                if row['split'] not in proof['outer_scopes'] or row['arm'] not in ('Native','B_old','S3','R-local_MSE','R-endpoint_MSE','R-endpoint_J4','IB_EN'):
                    continue
            elif row['arm'] not in ('IB_EN','AE0_EN','ID_TM2','R-endpoint_drop-direction'):
                continue
            row['origin']='signed_previous'
            book.tables[tab].append(row)
    previous=[r for r in book.tables['scores'] if r['origin']!='signed_previous']
    for source in (LAST,PRIOR):
        _,audit=certify(source)
        f=source/'scores.csv'
        assert sha(f)==audit['files']['scores.csv']
        ref={(r['split'],r['arm']):float(r['mse']) for r in read_csv(f) if r['policy']=='fixed'}
        errors=[abs(r['mse']-ref[r['split'],r['arm']]) for r in previous if (r['split'],r['arm']) in ref]
        assert max(errors)<2e-10
        proof['reference_replay'][source.name]=dict(matches=len(errors),max_error=max(errors))


@torch.inference_mode()
def evaluate():
    f=guard(OUT)
    assert all(sha(ROOT/p)==h for key in ('source','checkpoints') for p,h in f[key].items())
    s=study()
    train=s.get('train')[0]
    teacher,digest=full_teacher(s,train.x.device)
    matrix=torch.tensor(read_json(OUT/'transfer.json')['matrix'],device=train.x.device,dtype=torch.double)
    assert not any(p.requires_grad for p in s.triplets.source.backbone.parameters())
    book=Book()
    proof=dict(freeze_sha256=sha(OUT/'FROZEN.json'),independent=[],reference_replay={},outer_scopes=['holdout_'+k for k in f['outer']],
               teacher_sha256=digest,backbone=s.triplets.source.identity,denoising=[99,66,33,0],prior_cache=s.guards['train'])
    for scope,data in main_data(s):
        for arm,step,delta in baselines(s,data,teacher):
            book.add(scope,arm,data,delta,step,s.scale,'replayed_archive')
            if scope in ('development_extended','historical_unique') and arm in ('R-local_MSE','R-endpoint_J4','A-simple'):
                book.tables['structure'].append(dict(split=scope,arm=arm,**structure.metrics(data,delta,s.scale)))
        for arm,rec in f['models'].items():
            delta=get_output(arm,rec,s,data,s.scale,matrix)
            book.add(scope,arm,data,delta,rec['step'],s.scale,'new')
            score=book.tables['scores'][-1]['mse']
            if arm in f['formal']:
                independent=independent_score(data,delta)
                assert abs(score-independent)<1e-15
                view=subset(data,[0,1])
                perturb=SimpleNamespace(**vars(view))
                perturb.y=view.y.flip(0)+.125
                check=get_output(arm,rec,s,perturb,s.scale,matrix)
                # Different batch sizes may change the FP32 convolution accumulation order.
                control=get_output(arm,rec,s,view,s.scale,matrix)
                assert torch.equal(check,control)
                proof['independent'].append(dict(split=scope,arm=arm,numpy_mse=independent,absolute_delta=abs(score-independent),changed_truth_identical=True))
            if scope in ('development_extended','historical_unique'):
                book.tables['structure'].append(dict(split=scope,arm=arm,**structure.metrics(data,delta,s.scale)))
                if arm in f['formal']:
                    book.tables['history_interventions'].extend(interventions(s,scope,data,train,arm,rec,matrix))
            if scope=='development' and arm==f['winner']:
                with torch.inference_mode(False),torch.enable_grad():
                    target=((data.y[:3]-data.p[:3])/s.scale).clone()
                    h=((data.x[:3]-data.previous_p[:3])/s.scale).clone()
                    proof['math']=structure.math_checks(target,h,(delta[:3]/s.scale).clone())
        if scope=='development':
            book.tables['inference_cost']=timer(s,data,dict(f['models'],Local=archive('R-local_MSE',6000)),matrix)
        print('SCORED',scope,len(data.cases),flush=True)
    for scope,rec in f['outer'].items():
        plan=read_json(ROOT/'results/corrector_spacetime_validation/outer_split_manifest.json')[scope]
        data=subset(train,plan['held'])
        assert set(groups(data.cases))==set(plan['held_files']) and all(c['re']==plan['re'] for c in data.cases)
        arm=f['winner']
        if arm=='DelayTransfer':
            t=read_json(OUT/f'transfer_{scope}.json')
            assert set(t['tracks']).isdisjoint(plan['held_files'])
            mat=torch.tensor(t['matrix'],device=train.x.device,dtype=torch.double)
            scale=t['scale']
        else:
            assert set(rec['training_tracks']).isdisjoint(plan['held_files'])
            mat=None
            scale=s.scale
        v=get_output(arm,rec,s,data,scale,mat)
        label='holdout_'+scope
        book.add(label,arm,data,v,rec['step'],scale,'new_isolated')
        proof['independent'].append(dict(split=label,arm=arm,numpy_mse=independent_score(data,v),absolute_delta=abs(book.tables['scores'][-1]['mse']-independent_score(data,v))))
        assert proof['independent'][-1]['absolute_delta']<1e-15
        print('PRESSURE SCORED',scope,len(data.cases),flush=True)
    archive_tables(book,proof)
    for split in sorted({r['split'] for r in book.tables['scores']}):
        by_arm=defaultdict(dict)
        for row in book.tables['trajectories']:
            if row['split']==split:
                by_arm[row['arm']][row['trajectory']]=float(row['mse'])
        for arm in f['formal']:
            if arm not in by_arm:
                continue
            for control,other in by_arm.items():
                if control==arm:
                    continue
                a=by_arm[arm]
                assert set(a)==set(other)
                keys=sorted(a)
                v,w=(np.array([d[k] for k in keys]) for d in (a,other))
                book.tables['contrasts'].append(dict(split=split,arm=arm,control=control,**paired(v,w)))
    p,y=train.p[:2].double(),train.y[:2].double()
    proof['zero_is_native']=torch.equal(p+torch.zeros_like(p),p)
    proof['oracle_error']=float((p+(y-p)-y).abs().max())
    assert proof['zero_is_native'] and proof['oracle_error']<1e-15
    book.write()
    atomic_json(OUT/'verification.json',proof)


if __name__=='__main__':
    evaluate()
