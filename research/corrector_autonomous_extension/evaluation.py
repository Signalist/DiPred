"""Locked development checks, causal interventions and a prospective historical gate."""
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from research.corrector_autonomous_exploration import structure
from research.corrector_autonomous_exploration.evaluation import Book,altered_histories,baselines
from research.corrector_autonomous_exploration.selection import get_output as old_output
from research.corrector_autonomous_exploration.training import archive,metrics
from research.corrector_cross_window_spacetime.scoring import paired
from research.corrector_cross_window_spacetime.weights import load_archived
from research.corrector_incremental_structure.teachers import full_teacher
from research.corrector_residual_feedback.model import predict
from research.corrector_transfer_diagnosis.evaluate import independent_score
from . import dispersion,polyphase,reduced
from .data import CACHE,OLD,OUT,ROOT,atomic_json,dev,previous,quick,read_json,sha,subject,subset,write
from .motion import displace,pattern_velocity,transported
from .screen import ARMS,input_fields


def records():
    ret={}
    for p in sorted(OUT.glob('fit_*.json')):
        row=read_json(p)['rows'][-1]
        ret[row['arm']]=row
    for name in ('tile','wave'):
        for row in read_json(OUT/(name+'_screening.json'))['rows']:
            if row['split']=='quick_dev72':
                ret[row['arm']]=dict(row,step=0)
    assert len(ret)==12 and all(sha(ROOT/v['path'])==v['sha256'] for v in ret.values())
    return ret


def load(arm,rec,device):
    if arm in ARMS:
        return load_archived(rec,device)
    v=torch.load(ROOT/rec['path'],map_location=device,weights_only=True)
    if arm.startswith('TimeChannels'):
        net=polyphase.Head(2 if arm=='TimeChannels2' else 1,arm=='TimeChannelsWide').to(device)
        net.load_state_dict(v)
        return net.eval()
    return v


def output(arm,model,s,d,h=None,motion='correct'):
    history=d.x.double()-d.previous_p.double() if h is None else h
    if arm in ARMS:
        chunks=[]
        for x,p,z in zip(d.x.split(8),d.p.split(8),history.split(8)):
            hf=z.float()
            motion_cov=phase=torch.zeros_like(p)
            if 'Motion' in arm:
                if motion=='zero':
                    motion_cov=x[:,:,-1:]-p
                else:
                    vel=pattern_velocity(x)
                    motion_cov=transported(x,vel if motion=='correct' else -vel)-p
            if 'Phase' in arm:
                phase=displace(x-hf,hf,p)
            view=SimpleNamespace(x=x,p=p)
            inp=input_fields(view,s,arm,(motion_cov,phase),z)
            chunks.append(model(inp)*s.scale)
        return torch.cat(chunks)
    if arm.startswith('TimeChannels'):
        fac=2 if arm=='TimeChannels2' else 1
        return torch.cat([model(polyphase.encode(x,p,hf,s.norm,s.scale,fac))*s.scale for x,p,hf in zip(d.x.split(16),d.p.split(16),history.split(16))])
    if arm in reduced.ARMS:
        return reduced.forecast(d,arm,model,history.float())
    return dispersion.forecast(d,arm,model,history)


def gain_by_lead(d,a,b):
    def per(v):
        loss=(d.p.double()+v.double()-d.y.double()).square().mean((1,3,4)).cpu().numpy()
        return np.stack([loss[idx].mean(0) for idx in previous.groups(d.cases).values()])
    aa,bb=per(a),per(b)
    return [dict(lead=t,**paired(aa[:,t-1],bb[:,t-1])) if t else dict(lead=0,**paired(aa.mean(1),bb.mean(1))) for t in range(21)]


def latency(arm,model,s,case):
    for _ in range(3):
        output(arm,model,s,case)
    times=[]
    for _ in range(11):
        torch.cuda.synchronize()
        tic=perf_counter()
        output(arm,model,s,case)
        torch.cuda.synchronize()
        times.append(1000*(perf_counter()-tic))
    return median(times)


def comparisons(book,recs):
    out=[]
    for (scope,arm),a in book.cells.items():
        if arm not in recs:
            continue
        vs=['Native','Simple-2000','A-simple','B','R-local_MSE','R-endpoint_J4','S3','DelayTransfer']
        if recs[arm]['step'] in (1000,2000):
            vs.append('Local-'+str(recs[arm]['step']))
        vs.extend({'TimeChannelsWide':['TimeChannels1'],'TimeChannels2':['TimeChannels1'],
                   'MotionPhase':['Motion','Phase'],'TileReduced':['TileCenter','TileNoHistory'],
                   'WaveFrame':['WaveEuler','WaveNoHistory']}.get(arm,[]))
        for other in vs:
            b=book.cells[scope,other]
            keys=sorted(a)
            assert set(a)==set(b)
            av,bv=(np.stack([v[k] for k in keys]) for v in (a,b))
            for label,ts in [('all',slice(None)),('first_two',slice(0,2)),('later',slice(2,None))]:
                out.append(dict(split=scope,arm=arm,control=other,span=label,**paired(av[:,ts].mean(1),bv[:,ts].mean(1))))
    return out


@torch.inference_mode()
def run():
    s=subject()
    t0=perf_counter()
    train=s.get('train')[0]
    raw,ext=dev(s)
    data_cost=perf_counter()-t0
    recs=records()
    teacher,_=full_teacher(s,raw.p.device)
    old=read_json(OLD/'FROZEN.json')
    matrix=torch.tensor(read_json(OLD/'transfer.json')['matrix'],device=raw.p.device,dtype=torch.double)
    models={arm:load(arm,rec,raw.p.device) for arm,rec in recs.items()}
    book=Book()
    proof=[]
    inter=[]
    spatial=[]
    times=[]
    for sc,d in [('development',raw),('development_extended',ext)]:
        for arm,step,result in baselines(s,d,teacher):
            book.add(sc,arm,d,result,step,s.scale,'replayed_archive')
            if sc=='development_extended' and arm in ('R-local_MSE','A-simple'):
                spatial.append(dict(split=sc,arm=arm,**structure.metrics(d,result,s.scale)))
        for arm,step,rec in [('Local-1000',1000,archive('R-local_MSE',1000)),('Local-2000',2000,archive('R-local_MSE',2000)),
                             ('DelayTransfer',6000,old['models']['DelayTransfer'])]:
            m='Local' if arm.startswith('Local') else arm
            result=old_output(m,rec,s,d,s.scale,matrix)
            book.add(sc,arm,d,result,step,s.scale,'replayed_archive')
        for arm,rec in recs.items():
            model=models[arm]
            result=output(arm,model,s,d)
            book.add(sc,arm,d,result,rec['step'],s.scale,'rapid_development')
            row=book.tables['scores'][-1]
            check=independent_score(d,result)
            assert abs(check-row['mse'])<1e-15
            v=subset(d,[0,1])
            corrupted=SimpleNamespace(**vars(v))
            corrupted.y=v.y.flip(0)+.27
            a,b=(output(arm,model,s,q) for q in (v,corrupted))
            assert torch.equal(a,b) and torch.isfinite(result).all()
            proof.append(dict(split=sc,arm=arm,numpy_mse=check,mse_difference=abs(check-row['mse']),future_invariant=True))
            if sc=='development':
                n=sum(p.numel() for p in model.parameters()) if isinstance(model,torch.nn.Module) else rec['parameters']
                times.append(dict(arm=arm,parameters=n,feature_head_ms=latency(arm,model,s,subset(d,[0])),repeats=11,batch=1))
            if sc=='development_extended':
                spatial.append(dict(split=sc,arm=arm,**structure.metrics(d,result,s.scale)))
                if arm in ('Motion','MotionPhase','TimeChannels1','TimeChannelsWide','TileReduced','WaveFrame'):
                    for name,ids,h in altered_histories(d,train):
                        view=subset(d,ids)
                        new=result[ids] if name=='correct' else output(arm,model,s,view,h)
                        inter.extend(dict(arm=arm,split=sc,condition=name,windows=len(ids),**z)
                                     for z in gain_by_lead(view,result[ids],new))
                if arm in ('Motion','MotionPhase'):
                    for tag in ('zero','reverse'):
                        alt=output(arm,model,s,d,motion=tag)
                        inter.extend(dict(arm=arm,split=sc,condition='motion_'+tag,windows=len(d.cases),**z)
                                     for z in gain_by_lead(d,result,alt))
        print('DEV',sc,len(d.cases),len(recs),flush=True)
    for name,rows in book.tables.items():
        write(name,rows)
    contrast=comparisons(book,recs)
    write('contrasts',contrast)
    write('structure',spatial)
    write('history_interventions',inter)
    write('inference_cost',times)
    # Independent replay of signed parent development baselines, using only development rows.
    signed=read_json(OLD/'artifact_audit.json')
    assert sha(OLD/'scores.csv')==signed['files']['scores.csv']
    oldrows={(r['split'],r['arm']):float(r['mse']) for r in previous.read_csv(OLD/'scores.csv')
             if r['split'] in ('development','development_extended')}
    errors=[abs(oldrows[r['split'],r['arm']]-r['mse']) for r in book.tables['scores'] if (r['split'],r['arm']) in oldrows]
    assert max(errors)<2e-10
    gates=[]
    for arm in recs:
        cc=[r for r in contrast if r['arm']==arm and r['split']=='development_extended' and r['span']=='all'
            and r['control'] in ('A-simple','Simple-2000')]
        assert len(cc)==2
        gates.append(dict(arm=arm,eligible=all(r['pct']>=20 and r['improved']>=8 for r in cc),
                          relative={r['control']:r['pct'] for r in cc},improved={r['control']:r['improved'] for r in cc}))
    atomic_json(OUT/'selections.json',dict(development_only=True,gate='each simple baseline >=20% and >=8/12 tracks',
                rows=gates,qualified=[r['arm'] for r in gates if r['eligible']]))
    p,y=raw.p[:3].double(),raw.y[:3].double()
    assert torch.equal(p+torch.zeros_like(p),p)
    oracle=float((p+(y-p)-y).abs().max())
    assert oracle<1e-15
    atomic_json(OUT/'verification.json',dict(numpy=proof,zero_is_native=True,oracle_error=oracle,
                development_baseline_replay_max=max(errors),development_baseline_cells=len(errors),
                backbone_frozen=not any(p.requires_grad for p in s.triplets.source.backbone.parameters()),
                denoising=read_json(OUT/'native_releases_development_extended.json')['denoising'],source_guards=s.guards,
                data_restore_seconds=data_cost,train_windows=len(train.cases),train_tracks=len(previous.groups(train.cases)),
                quick_windows=len(quick(ext).cases),development_windows=len(ext.cases),historical_opened=False))
    print('GATE',[(r['arm'],round(r['relative']['A-simple'],3)) for r in gates],flush=True)


if __name__=='__main__':
    run()
