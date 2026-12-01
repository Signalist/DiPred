"""Check deploy/scoring agreement and the projected sufficient statistic against raw fields on source development."""
import sys
import numpy as np
import torch
from reliability.backbone import configure
from .data import OUT,CACHE,WEIGHTS,cases,read,save
from .deploy import Forecast
from .rollout import Runner
from .preview import predict,WIDTH
from .policy import orderless_descriptors

def audit(domain):
    rows=cases(domain+'_dev')[:2];x=read(rows,0,20);y=read(rows,20,1200)
    run=Runner(domain,domain,42);res=[];f=np.load(CACHE/f'preview_{domain}_dev_42.npz')
    with torch.inference_mode():
        for arm in ('native','reference','legacy','oldopen','smooth','smoothopen','oscillator','pod_compact_ordered','pod_compact_observed','opod_compact_ordered'):
            production=Forecast(domain,42,arm)
            for H in ((20,80,200,1200) if arm=='pod_compact_ordered' else (200,1200)):
                pred=production(x,H);ref=run.forecast(x,H,arm)
                ratio=float((pred-ref).abs().max()/x.square().mean().sqrt())
                loss=float((pred-y[:,:,:H]).square().mean())
                if ratio>1.e-3:raise RuntimeError((domain,arm,H,ratio))
                res.append(dict(arm=arm,H=H,absolute_max_over_prefix_rms=ratio,prediction_mse=loss))
        lib=run.ref.build(x,1200);b=run.native(x,run.native.scale(x));r=lib['R'][:,:,:20]
        perm=[7,14,1,18,5,12,3,16,9,0,17,4,13,8,19,2,11,6,15,10]
        ordered=orderless_descriptors(x,lib,b)
        shuffled=orderless_descriptors(x,lib,r+(b-r)[:,:,perm])
        gap=max(float((lhs-rhs).abs().max()) for lhs,rhs in zip(ordered,shuffled))
        if gap>1.e-4:raise RuntimeError(('unordered comparator',gap))
        cfg=np.load(WEIGHTS/f'preview_{domain}_42.npz')
        X=np.column_stack([np.log(f['unit'][:2]),f['ordered'][:2,5:]])
        keys=['compact_ordered_'+k for k in ('mu','std','coef','limit')]
        a=predict(X,*[cfg[k] for k in keys])*cfg['compact_ordered_shrink']
        diff=(a*(a-2*f['y'][:2,:,:WIDTH])).sum(2)*f['unit'][:2,None]**2
        diff[:,:sum(run.hand['smooth'])]=0
        expect=f['loss'][:2]+diff
        real=Forecast(domain,42,'pod_compact_ordered')(x,1200)
        actual=(real-y).square().mean((1,3,4)).reshape(2,60,20).mean(2).cpu().numpy()
        relative=float(np.max(np.abs(actual-expect)/np.maximum(expect,1.e-9)))
        if relative>1.e-3:raise RuntimeError(('loss from sufficient statistics',relative))
    save(OUT/f'deployment_audit_{domain}.json',dict(rows=res,unordered_max_change=gap,projected_vs_raw_max_relative_mse=relative))
    print('deploy audit',domain,max(row['absolute_max_over_prefix_rms'] for row in res),gap,relative,flush=True)
if __name__=='__main__':
    configure();audit(sys.argv[1])
