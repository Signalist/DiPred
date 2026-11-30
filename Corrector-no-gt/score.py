"""Own-trajectory scoring. Forecast is committed in memory before reading the future."""
import argparse
import json
import time

import numpy as np
import torch

from flow import ROOT, SOURCE, RESULTS, Native, blocks, cases, fields, table, zero
from correct import Readout


def load(arm,stride,seed):
    if arm=='equilibrium':
        from equilibrium import Equilibrium
        return Equilibrium()
    if arm.startswith('bridge'):
        from bridge import Bridged
        assert stride==20
        return Bridged(arm,seed)
    if arm.startswith('res'):
        from motion_bank import Path
        assert stride==20
        return Path(arm,seed)
    if arm=='native':
        return zero
    if arm=='initial':
        return lambda i,h,b,t: i.mean(2,keepdim=True)-b
    if arm.startswith('old'):
        from research.corrector_consistency.model import PointCorrector
        folder=SOURCE/'results/corrector_consistency'
        cfg=json.loads((folder/'config.json').read_text())
        armcode=arm[-1]
        ck=torch.load(folder/'checkpoints'/f'{armcode}_1000.pt',map_location='cuda')
        model=PointCorrector().cuda().eval()
        model.load_state_dict(ck['model'])
        m,s=[torch.tensor(cfg[k],device='cuda').reshape(1,2,1,1,1) for k in ('channel_mean','channel_scale')]
        assert stride==20
        return lambda i,h,b,t: model((h-m)/s,(b-m)/s)*cfg['training_rms']
    if arm.startswith('nn'):
        from neural import load_net
        return load_net(arm,stride,seed)
    if arm.startswith('tr'):
        from transport import Traced
        return Traced(arm,stride,seed)
    if arm.startswith('analog'):
        from analog import Analog
        return Analog(arm,stride,seed)
    if arm.startswith('rr'):
        from reduced import load_reduced
        return load_reduced(arm,stride,seed)
    if arm.startswith('atlas') or arm.startswith('pod'):
        from atlas import atlas_readout
        return atlas_readout(arm,stride,seed)
    return Readout(arm,torch.load(ROOT/'models'/f'{arm}_s{stride}_seed{seed}_r1.pt',map_location='cuda'))


def score(arm,stride,seed,native,starts,split='development',cohort=None):
    horizon=400
    source=cases(split,starts,horizon) if cohort is None else cohort
    action=load(arm,stride,seed)
    by_frame,windows=[],[]
    wall=0
    for i in range(0,len(source),6):
        rows=source[i:i+6]
        initial=fields(rows,0,20)
        torch.cuda.synchronize()
        begin=time.perf_counter()
        pred=torch.cat([q for _,_,_,q in blocks(native,initial,horizon,stride,action)],dim=2)
        torch.cuda.synchronize()
        wall+=time.perf_counter()-begin
        truth=fields(rows,20,horizon)
        mse=(pred-truth).square().mean((-1,-2)).cpu().numpy()
        for j,row in enumerate(rows):
            for t in range(horizon):
                by_frame.append(dict(file=row['file'],group=row['group'],start=row['start'],lead=t+1,
                            u=mse[j,0,t],v=mse[j,1,t],mse=mse[j,:,t].mean()))
        for t in range(0,horizon,20):
            p,y=pred[:,:,t:t+20],truth[:,:,t:t+20]
            avg=lambda z:z.square().flatten(1).mean(1)
            pp=p-p.mean(2,keepdim=True)
            yy=y-y.mean(2,keepdim=True)
            def spatial_derivatives(z):
                # Coordinate y decreases with row, so dv/dx-du/dy has plus sign.
                return (z[:,1,:,:,2:]-z[:,1,:,:,:-2])[:,:,1:-1,:]+(z[:,0,:,2:,:]-z[:,0,:,:-2,:])[:,:,:,1:-1]
            vorticity_p=spatial_derivatives(p)
            vorticity_y=spatial_derivatives(y)
            vp=avg(vorticity_p)
            vy=avg(vorticity_y)
            metrics=dict(mse=avg(p-y),mean_error=avg((p-y).mean(2,keepdim=True)),
                         fluct_error=avg(pp-yy),fluct_pred=avg(pp),fluct_true=avg(yy),
                         fluct_alignment=(pp*yy).flatten(1).mean(1)/(avg(pp)*avg(yy)).sqrt().clamp_min(1e-14),
                         vorticity_mse_grid=avg(vorticity_p-vorticity_y)/4,
                         vorticity_energy_ratio=vp/vy,finite=torch.isfinite(p).flatten(1).all(1),
                         jump_error=avg((pred[:,:,t]-(pred[:,:,t-1] if t else initial[:,:,-1]))-
                                        (truth[:,:,t]-(truth[:,:,t-1] if t else initial[:,:,-1]))))
            for j,row in enumerate(rows):
                windows.append(dict(file=row['file'],group=row['group'],start=row['start'],first=t+1,
                                   **{k:float(v[j]) for k,v in metrics.items()}))
    folder=RESULTS/split
    folder.mkdir(exist_ok=True)
    tag=f'{arm}_s{stride}_seed{seed}_o'+'-'.join(map(str,starts))
    table(folder/(tag+'_frames.csv'),by_frame)
    table(folder/(tag+'_windows.csv'),windows)
    def period(a,b):
        return np.mean([r['mse'] for r in windows if a<=r['first']<=b])
    summary=dict(arm=arm,stride=stride,seed=seed,starts=starts,tracks=len(set(r['file'] for r in source)),
                mse20=period(1,20),mse200=period(1,200),tail200=period(161,200),mse400=period(1,400),
                tail400=period(361,400),elapsed=wall,seconds_per_400=wall/len(source),calls=horizon//stride*4)
    (folder/(tag+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
    print(summary,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--arms',nargs='+',required=True)
    a.add_argument('--stride',type=int,default=20)
    a.add_argument('--seed',type=int,default=42)
    a.add_argument('--starts',type=int,nargs='+',default=[400,40])
    args=a.parse_args()
    with torch.no_grad():
        native=Native()
        for arm in args.arms:
            score(arm,args.stride,args.seed,native,args.starts)
