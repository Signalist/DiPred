"""Matched whole-trajectory comparisons for the two prespecified mechanisms."""
import numpy as np
import pandas as pd
import torch
from ..paths import HERE, load, save
from ..train import DOMAINS, SEEDS


def paired(table, task, label, left, right, region):
    rows=[]
    rng=np.random.default_rng(903180)
    primary=[]
    ratios=[]
    for domain,f in table.groupby(level='domain'):
        m=f[[left,right]].to_numpy()
        samples=m[rng.integers(len(m),size=(5000,len(m)))].mean(axis=1)
        boot=samples[:,0]/samples[:,1]
        ratio=m[:,0].mean()/m[:,1].mean()
        lo,hi=np.quantile(100*(1-boot),[.025,.975])
        rows.append(dict(task=task,contrast=label,region=region,domain=domain,left=left,right=right,
                         mse_left=m[:,0].mean(),mse_right=m[:,1].mean(),gain=100*(1-ratio),low=lo,high=hi))
        if domain in DOMAINS:
            primary.append(boot)
            ratios.append(ratio)
    lo,hi=np.quantile(100*(1-np.mean(primary,axis=0)),[.025,.975])
    rows.append(dict(task=task,contrast=label,region=region,domain='primary',left=left,right=right,
                     gain=100*(1-np.mean(ratios)),low=lo,high=hi))
    return rows


def main():
    res=HERE/'results';lock=load(res/'outer-lock.json');output=[];cost=[]
    natives={}
    for task in ('A','B'):
        dst=res/task
        s=lock[task];primary=s['primary'];examined=s['examined']
        w=pd.read_csv(dst/'window-channel.csv.gz')
        all_windows=w.groupby(['domain','file','arm','k']).issued.mean().unstack('arm')
        natives[task]=all_windows.native
        prescored=pd.read_csv(dst/'paired.csv').set_index(['arm','domain'])
        contrasts=[('selected_vs_native',primary,'native'),('strong_simple_vs_native',s['simple'],'native'),
                   ('selected_vs_simple',primary,s['simple']),('examined_vs_reference',examined,s['reference'])]
        if task=='A':
            contrasts.extend([('writeback_same_weights','route_closed','route_open'),
                              ('cancel_fifth','skip_fifth_closed','route_closed'),
                              ('spatial_vs_point',examined,'point_same_size'),
                              ('retrained_closed_vs_open','A3-closed','A2-spectral')])
        else:
            contrasts.extend([('one_residual_vs_none','direct','no_memory'),('prefix_vs_recent','prefix_direct','direct'),
                              ('simple_adamw_vs_frozen','simple_online','simple')])
            for name,row in s['arms'].items():
                if row['config'].get('adapt') and name+'-frozen' in s['arms']:
                    contrasts.append(('parameter_update_'+name,name,name+'-frozen'))
            if 'point_same_size' in s['arms']:
                cfg=s['arms']['point_same_size']['config']
                spatial=next((n for n,row in s['arms'].items() if row['config'].get('custom') and row['config'].get('space')!='point'
                              and row['config'].get('adapt',False)==cfg.get('adapt',False)), None)
                if spatial:contrasts.append(('spatial_vs_point',spatial,'point_same_size'))
        for label,left,right in contrasts:
            for region,ks in [('full',range(9)),('cold',[0]),('after_first',range(1,9)),
                              ('fifth',[4]),('after_fifth',range(5,9))]:
                table=all_windows.loc[all_windows.index.get_level_values('k').isin(ks)].groupby(['domain','file']).mean()
                contrast_rows=paired(table,task,label,left,right,region)
                if region=='full' and right==s['reference']:
                    for result in contrast_rows:
                        official=prescored.loc[(left,result['domain'])]
                        assert np.isclose(result['gain'],official.gain,rtol=1e-10,atol=1e-10)
                        result.update(low=official.low,high=official.high)
                output.extend(contrast_rows)
        timing=pd.read_csv(dst/'cost.csv')
        for arm,row in s['arms'].items():
            source=arm[:-7] if arm.endswith('-frozen') else arm
            if source.startswith('point_same_size'):source='point'
            if source in ('route_closed','route_open','skip_fifth_closed'):source=examined
            if source in ('simple_online','simple_slow'):source='simple'
            for seed in SEEDS:
                fit=next(p for p in [res/'fits'/task/source/str(seed)/'fit.json',
                                     res/'attempts'/task/source/str(seed)/'fit.json'] if p.exists())
                log=load(fit)
                t=timing[(timing.arm==arm)&(timing.seed==seed)].iloc[0]
                params=torch.load(res/'checkpoints'/row['checkpoints'][str(seed)],map_location='cpu')
                if 'state' in params:
                    nparam=sum(v.numel() for n,v in params['state'].items() if n not in ('mean','sd'))
                else:
                    nparam=params['weights'].numel() if 'weights' in params else 0
                cost.append(dict(trainable_readout_parameters=nparam,task=task,arm=arm,seed=seed,offline_source=source,offline_seconds=log['seconds'],
                                 train_selection_calls=log['training_and_selection_native_calls'],
                                 train_block_exposures=log['block_exposures'],train_updates=log['updates'],
                                 predict_ms_block=1000*t.predict_seconds/t.backbone_calls,
                                 reveal_ms_block=1000*t.reveal_seconds/t.backbone_calls,updates=t.param_updates,
                                 total_test_seconds=t.seconds,backbone_calls=t.backbone_calls,denoiser_calls=t.denoisers))
    cold=[]
    for task in ('A','B'):
        r=pd.read_csv(res/task/'receipts.csv.gz')
        cold.append(r[(r.arm=='native') & (r.k==0)].set_index(['domain','file','start','seed'])[['h','b','z']].sort_index())
    assert cold[0].equals(cold[1])
    save(res/'cross-task.json',dict(native_cold_receipts_compared=len(cold[0]),identical_fields_and_histories=True))
    refresh=pd.concat(natives,axis=1)
    for region,ks in [('full',range(9)),('cold',[0]),('after_first',range(1,9))]:
        v=refresh.loc[refresh.index.get_level_values('k').isin(ks)].groupby(['domain','file']).mean()
        output.extend(paired(v,'B vs A','native_refresh','B','A',region))
    pd.DataFrame(output).to_csv(res/'contrasts.csv',index=False)
    pd.DataFrame(cost).to_csv(res/'costs.csv',index=False)


if __name__=='__main__':
    main()
