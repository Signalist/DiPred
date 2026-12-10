"""Frozen cross-geometry and cross-backbone transfer. Fields are kept off Git."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from common import legal
from evaluate_v2 import Evaluator
from fit_state import WEIGHTS, device, restored
from point import Local
from state_data import LinearStageRelease, load_one, predict_cached, CHECKPOINT, Native, UNIT, acquire, file_hash, unpack
from transport import draw, load_flow

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[4]
ARCHIVE = Path(os.environ.get('PIV_ARCHIVE',WORKSPACE/'OLD/DATASET-5PDE'))
KIT = Path(os.environ.get('REALPDE_KIT',WORKSPACE/'OLD/REALPDE/realpde_t2_starting_kit_v6'))
ALT = KIT.parent/'realpdebench-competition/checkpoint/sim_real_ft/sim_real_fno.pth'
CACHE = Path(os.environ.get('CAMPAIGN_TRANSFER_CACHE','/tmp/dipred-campaign-transfer'))
PANEL = ROOT/'panel.json'


def source(r, origins):
    import pyarrow as pa
    path = ARCHIVE/r['domain']/'hf_dataset/real'/r['shard']
    with pa.memory_map(str(path)) as m:
        reader = pa.ipc.open_stream(m,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2,13]))
        for _ in range(r['batch']+1):
            batch=reader.read_next_batch()
        i=r['row']
        assert batch['sim_id'][i].as_py()==r['file']
        times=np.frombuffer(batch['t'][i].as_buffer(),'<f8')[::r['stride']]
        raw=[np.frombuffer(batch[key][i].as_buffer(),'<f4').reshape(r['dims'])[::r['stride']] for key in ('u','v')]
        parts=[]
        for origin in origins:
            assert np.allclose(np.diff(times[origin:origin+40]),.02,rtol=.001,atol=2e-5)
            array=np.stack([a[origin:origin+40] for a in raw],1)
            parts.append(F.interpolate(torch.from_numpy(array),size=(32,64),mode='area').transpose(0,1))
        return torch.stack(parts).contiguous(), times[origins].tolist()


@torch.inference_mode()
def issue_panel():
    device()
    assert (ROOT/'transfer_freeze.json').exists()
    CACHE.mkdir(exist_ok=True)
    registry=json.loads(PANEL.read_text())
    native=Native()
    linear=LinearStageRelease()
    simple=load_one('simple',42)
    direct=restored('direct_long',42)
    norm=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
    sys.path.insert(0,str(KIT))
    from load_baseline import load_baseline
    alt,_=load_baseline(str(ALT),device='cuda')
    alt.eval()
    mi,mt,si,st=[a.cuda() for a in torch.load(KIT/'example_data/mean_std_real.pt')]
    si=torch.where(si==0,torch.ones_like(si),si)
    st=torch.where(st==0,torch.ones_like(st),st)
    records=[]
    for r in registry['selected']:
        uv,times=source(r,registry['origins'])
        x=uv[:,:,:20].cuda().contiguous()
        b,feat,lin,calls=acquire(native,x,linear)
        sim=predict_cached(simple,native,x,b)
        assert calls==4*len(x)
        v=b+UNIT*unpack(direct((feat-norm['mean'])/norm['scale'])[0])
        three=torch.cat((x,torch.zeros_like(x[:,:1])),1).permute(0,2,3,4,1)
        pred=(alt((three-mi)/si)*st+mt)[...,:2].permute(0,4,1,2,3)
        assert torch.isfinite(pred).all() and torch.isfinite(v).all()
        name=r['domain']+'-'+r['file']+'.pt'
        payload=dict(linear=lin.cpu(),simple=sim.cpu(),x=x.cpu(),b=b.cpu(),v=v.cpu(),f=feat.cpu(),fno=pred.cpu(),y=uv[:,:,20:].contiguous())
        torch.save(payload,CACHE/name)
        records.append(dict(domain=r['domain'],file=r['file'],times=times,origins=registry['origins'],
                            cache=name,sha256=file_hash(CACHE/name),input_sha256=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest(),
                            target_sha256=hashlib.sha256(payload['y'].numpy().tobytes()).hexdigest(),denoise=calls,fno_calls=len(x)))
    (ROOT/'transfer_cache.json').write_text(json.dumps(dict(panel=file_hash(PANEL),backbone=file_hash(CHECKPOINT),
         alt=file_hash(ALT),alt_normalization=file_hash(KIT/'example_data/mean_std_real.pt'),rows=records),indent=2)+'\n')


def point_metrics(meta,name,pred,target,baseline):
    err=pred-target
    inc=pred-baseline
    dot=(inc*(target-baseline)).mean((1,2,3,4))
    power=inc.square().mean((1,2,3,4))
    ms=err.square().mean((1,3,4))
    meanerr=err.mean(2,keepdim=True)
    dynamic=(err-meanerr).square().mean((1,2,3,4))
    return [dict(**m,arm=name,lead=t+1,mse=ms[i,t].item(),mean_field=meanerr[i].square().mean().item(),
                dynamic=dynamic[i].item(),dot=dot[i].item(),energy=power[i].item()) for i,m in enumerate(meta) for t in range(20)]


@torch.inference_mode()
def score():
    import budget_lib
    from coupled_model import MixedPrior, load_generator
    from temporal_control import Temporal
    from queries import proxy, query
    from scoring import empirical_crps
    from objectives import restored as objective
    device()
    lock=json.loads((ROOT/'transfer_freeze.json').read_text())
    for p,sha in lock['weights'].items():
        assert file_hash(ROOT/p)==sha,p
    release=json.loads((ROOT/'transfer_cache.json').read_text())
    assert release['panel']==file_hash(PANEL)
    evaluator=Evaluator('campaign')
    law=evaluator.priors['separable']
    diff=Local('difference').cuda().eval()
    diff.load_state_dict(torch.load(ROOT.parent/'residual_joint_law/difference.pt')['weights'])
    nets={'corr_2400':(load_flow('correlated'),4),'corr_w72':(budget_lib.restored('correlated',72,'full',4800),4),
          'joint_objective':(objective('joint',42),2),'local_objective':(objective('local',42),2)}
    mixed=MixedPrior()
    triangular={a:load_generator(a,42) for a in ['haarscore','pixelscore']}
    temporal=Temporal()
    independent_native=Native()
    point=[]
    # Optional routes enter only at predeclared weights named in the freeze.
    extra=lock.get('fine',[])
    if extra:
        from fine_point import load_fine
        fine={a+tag:load_fine(a,seed,tag=tag) for a,seed,tag in extra}
    for j,r in enumerate(release['rows']):
        path=CACHE/r['cache']
        assert file_hash(path)==r['sha256']
        p=torch.load(path,map_location='cuda')
        for ref in ['dipred_direct','dipred_native','fno_native']:
            b=p['fno'] if ref=='fno_native' else p['b']
            v=p['v'] if ref=='dipred_direct' else b
            z=legal(p['x'],b,v)
            e=p['y']-v
            s=law.scale(z)
            meta=[dict(split=r['domain'],file=r['file'],origin=o,reference=ref) for o in r['origins']]
            for name,field in [('native',b),('reference',v),('difference',v+diff(z))]:
                point+=point_metrics(meta,name,field,p['y'],v)
            if ref=='dipred_direct':
                for label in ['linear','simple']:
                    point+=point_metrics(meta,label,p[label],p['y'],v)
                h=(p['x']-independent_native.mean)/independent_native.std
                native_members=[]
                for rep in range(4):
                    rollout=independent_native.net.rollout(h.repeat(8,1,1,1,1),seed=200000+4*j+rep,sign=1)
                    native_members.append((rollout*independent_native.std+independent_native.mean).reshape(8,*h.shape)-v)
                evaluator.ensemble(meta,'stochastic_native',torch.cat(native_members),e,[16,32])
            if extra and ref=='dipred_direct':
                for name,m in fine.items():
                    point+=point_metrics(meta,'fine_'+name,v+m(z,p['f']),p['y'],v)
            evaluator.scalar(meta,s,e)
            cdf=evaluator.stat['scalar_cdf'].T.contiguous()
            qtruth=query(e)
            generator=torch.Generator(device='cuda').manual_seed(30014+j)
            uniforms=torch.rand(6,32*len(z),device='cuda',generator=generator)
            ids=torch.searchsorted(cdf,uniforms).clamp_max(cdf.shape[1]-1)
            vals=evaluator.stat['scalar_values'].T.gather(1,ids).reshape(6,32,len(z)).permute(1,2,0)*proxy(s)
            lo,hi=torch.quantile(vals,vals.new_tensor([.05,.95]),dim=0)
            evaluator.scores(meta,'scalar32',32,qtruth,empirical_crps(vals,qtruth),lo,hi)
            eps=mixed.sample(s,32,torch.Generator(device='cuda').manual_seed(30014+j))
            evaluator.ensemble(meta,'mixed',eps,e,[32])
            for label,generator in triangular.items():
                evaluator.ensemble(meta,label,generator.sample(z,s,eps),e,[32])
            for name in ['separable','joint']:
                law0=evaluator.priors[name]
                prior=law0.sample(s,32,torch.Generator(device='cuda').manual_seed(30014+j))
                evaluator.ensemble(meta,name,prior,e,[32])
                if name=='separable':
                    evaluator.ensemble(meta,'spatial_mean_separable',prior+diff(z),e,[32])
                    for label in ['pooled','rbf','conditional_time']:
                        evaluator.ensemble(meta,label,temporal.sample(label,z,s,prior),e,[32])
                    for label,(model,nfe) in nets.items():
                        samples=draw(model,z,s,prior,nfe)
                        evaluator.ensemble(meta,label,samples,e,[32])
                        if label=='corr_w72':
                            evaluator.ensemble(meta,'wide_mean_prior',prior-prior.mean(0)+samples.mean(0),e,[32])
                            point+=point_metrics(meta,'wide_iid',v+samples.mean(0),p['y'],v)
                            alt=draw(model,z,s,torch.cat((prior[:16],-prior[:16])),nfe)
                            point+=point_metrics(meta,'wide_antithetic',v+alt.mean(0),p['y'],v)
    for name,data in [('queries',evaluator.out),('fields',evaluator.fields),('point',point)]:
        pd.DataFrame(data).to_csv(ROOT/f'transfer_{name}.csv.gz',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['issue','score'])
    args=p.parse_args()
    (issue_panel if args.action=='issue' else score)()
