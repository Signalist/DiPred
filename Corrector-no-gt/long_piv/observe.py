"""Score every frozen forecast and retain equality failures per window, including their MSE contribution."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from reliability.backbone import configure
from residual_evolution.score import window_stats
from . import evaluate as frozen
from .portable import verified
from .io_data import CACHE, RESULTS, SEEDS
from .targets import COHORTS


def blocks(v):
    return v.reshape(len(v),2,40,20,32,64).transpose(1,2).reshape(-1,2,20,32,64)


@torch.no_grad()
def score(released,x,y,rows):
    keys=pd.DataFrame([{k:r[k] for k in ('re','file','start')} for r in rows])
    win_keys=keys.loc[keys.index.repeat(40)].reset_index(drop=True).assign(first=np.tile(np.arange(1,801,20),len(rows)))
    frame_keys=keys.loc[keys.index.repeat(800)].reset_index(drop=True).assign(lead=np.tile(np.arange(1,801),len(rows)))
    target=y.cuda(); tb=blocks(target); obs=x.cuda()
    prior_t=torch.cat([obs[:,:,-1:],target[:,:,19:-1:20]],2).transpose(1,2).reshape(-1,2,32,64)
    frame_tables=[];win_tables=[]
    for arm,forecast in released.items():
        assert torch.isfinite(forecast).all(),(arm,'nonfinite release')
        v=forecast.cuda()
        vb=blocks(v)
        prior_p=torch.cat([obs[:,:,-1:],v[:,:,19:-1:20]],2).transpose(1,2).reshape(-1,2,32,64)
        stats=window_stats(vb,tb,prior_p,prior_t)
        vals=torch.stack(list(stats.values()),1).cpu().numpy()
        err=(v-target).square().mean((1,3,4)).cpu().numpy().reshape(-1)
        assert np.isfinite(vals).all() and np.isfinite(err).all(),arm
        frame_tables.append(frame_keys.assign(arm=arm,mse=err))
        win_tables.append(pd.concat([win_keys.assign(arm=arm),pd.DataFrame(vals,columns=stats.keys())],axis=1))
    wins=pd.concat(win_tables,ignore_index=True)
    # These are measurement checks on predictions issued by the original source code.
    def energy(v):
        return (v-v.mean(2,keepdim=True)).square().mean((2,3,4))
    p,m,e=[blocks(released['common_'+a].cuda().double()) for a in ('plus','minus','energy')]
    unit=obs.double().square().mean((2,3,4)).sqrt().clamp_min(1e-9).repeat_interleave(40,0)
    mu=((p-m).mean(2).square().mean((2,3)).sqrt()/unit).amax(1)
    sig=((energy(p)-energy(m)).abs()/unit.square()).amax(1)
    eq=((energy(p)-energy(e)).abs()/unit.square()).amax(1)
    gaps=torch.stack([mu,sig,eq],1).cpu().numpy()
    # Exact double-precision loss attribution using the published float32 fields.
    gt=tb.double()
    l=lambda v:v.square().mean((1,2,3,4))
    mean_term=l((m-gt).mean(2,keepdim=True))-l((p-gt).mean(2,keepdim=True))
    energy_term=(energy(m)-energy(p)).mean(1)
    signed=2*((p-p.mean(2,keepdim=True)-m+m.mean(2,keepdim=True))*(gt-gt.mean(2,keepdim=True))).mean((1,2,3,4))
    observed=l(m-gt)-l(p-gt)
    normal=l(gt).clamp_min(1e-20)
    assert ((observed-mean_term-energy_term-signed).abs()/normal).max()<1e-8
    audit=win_keys.assign(normalized_mean_gap=gaps[:,0],normalized_energy_gap=gaps[:,1],
                          normalized_matched_gap=gaps[:,2],original_threshold_pass=gaps.max(1)<1e-4,
                          delta_loss=observed.cpu().numpy(),mean_contribution=mean_term.cpu().numpy(),
                          energy_contribution=energy_term.cpu().numpy(),signed_contribution=signed.cpu().numpy())
    return pd.concat(frame_tables,ignore_index=True),wins,audit


@torch.no_grad()
def run(domain,name,seed,batch=6):
    seal=verified()
    records=json.loads((RESULTS/f'sources_{domain}.json').read_text())
    expected={(r['file'],s) for r in seal['cohorts'][domain] for s in r['starts']}
    assert {(r['file'],r['start']) for r in records}==expected
    directory=CACHE/'confirm'/domain
    configure()
    system=frozen.System(name,seed)
    cheap=(name=='fno_cylinder' and seed==7)
    frames=[];windows=[];checks=[];times=[]
    for i in range(0,len(records),batch):
        rows=records[i:i+batch]
        x=frozen.arrays(directory,rows,'x')
        t=time.monotonic()
        released=frozen.predict(system,x.cuda(),domain=='naca')
        times.append(time.monotonic()-t)
        if cheap:
            released['persistence']=x[:,:,-1:].expand(-1,-1,800,-1,-1)
            released['prefix_mean']=x.mean(2,keepdim=True).expand(-1,-1,800,-1,-1)
        y=frozen.arrays(directory,rows,'y')
        f,w,a=score(released,x,y,rows)
        frames.append(f);windows.append(w);checks.append(a)
    checks=pd.concat(checks,ignore_index=True)
    tag=f'{domain}_{name}_{seed}'
    regression={}
    for key,part in [('frames',pd.concat(frames,ignore_index=True)),('windows',pd.concat(windows,ignore_index=True)),('common_audit',checks)]:
        dest=RESULTS/f'{key}_{tag}.csv.gz'
        if key in ('frames','windows') and dest.exists():
            old=pd.read_csv(dest)
            ids=['file','start','arm','lead' if key=='frames' else 'first']
            a,b=old.set_index(ids).sort_index(),part.set_index(ids).sort_index()
            assert a.index.equals(b.index)
            regression[key]=float((a.mse-b.mse).abs().max())
            assert np.allclose(a.mse,b.mse,rtol=2e-5,atol=1e-10),regression
        tmp=dest.with_suffix('.tmp.gz')
        part.to_csv(tmp,index=False,compression={'method':'gzip','compresslevel':2})
        tmp.replace(dest)
    audit=dict(domain=domain,system=name,seed=seed,records=len(records),batch=batch,
               max_normalized_common_mean_rms=float(checks.normalized_mean_gap.max()),
               max_normalized_common_energy_gap=float(checks.normalized_energy_gap.max()),
               max_normalized_matched_energy_gap=float(checks.normalized_matched_gap.max()),
               windows_over_frozen_tolerance=int((~checks.original_threshold_pass).sum()),
               windows_checked=len(checks),batch_release_seconds=times,comparison_to_pre_amendment_scores=regression)
    (RESULTS/f'audit_{tag}.json').write_text(json.dumps(audit)+'\n')
    print(tag,len(records),'over tolerance',audit['windows_over_frozen_tolerance'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--domains',nargs='+',default=COHORTS)
    ap.add_argument('--systems',nargs='+',default=frozen.SYSTEMS)
    ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args=ap.parse_args()
    for domain in args.domains:
        for name in args.systems:
            for seed in args.seeds:
                run(domain,name,seed)
