"""Check release bindings, physical lead coverage, gain algebra and historical replay from saved CSVs."""
import numpy as np
import pandas as pd
from .core import HERE,LONG,OUT,ROOT,SEEDS,digest,json,torch,write_json
from .score import BASE,BLOCKS,FRAMES,HIST,TRAINED
from .summarize import tags
from .data import inventory,measured
from .predict import Forecast
from .core import configure


@torch.no_grad()
def reproduce_batch_sizes(role,method,seed,old,frame_scores):
    # Historical TS ran batches of 12, this study scored batches of 6.
    # Independently reproduce each publication at its actual batch shape.
    configure()
    h,y,rows=measured(role,200)
    model=Forecast(method,seed)
    truth=y.transpose(1,2).flatten(2,3)
    lookup={(r['file'],r['start']):i for i,r in enumerate(rows)}
    order=[lookup[file,int(start)] for file,start in zip(old['trajectory'],old['start'])]
    x=h[order];t=truth[order]
    def run(size,double):
        values=[]
        for xx,yy in zip(x.split(size),t.split(size)):
            field=model(xx,200);target=yy.cuda()
            if double: field,target=field.double(),target.double()
            values.append((field-target).square().mean((-1,-2)).cpu().numpy())
        return np.concatenate(values)
    archived=run(12,False);current=run(6,True)
    observed=np.stack([frame_scores.loc[(file,start)].sort_index().to_numpy().reshape(2,200)
                       for file,start in zip(old['trajectory'],old['start'])])
    a=float(abs(archived-old['mse']).max());b=float(abs(current-observed).max())
    assert max(a,b)<4e-8,(method,role,a,b)
    return dict(role=role,method=method,seed=seed,historical_batch12_max=a,current_batch6_max=b,
                cross_batch_raw_max=float(abs(archived-current).max()))

def check():
    lock=json.loads((OUT/'study-lock.json').read_text())
    for key,name in [('protocol','protocol.json'),('extra_protocol','control-protocol.json'),('strong_protocol','strong-protocol.json')]:
        assert lock[key]==digest(HERE/name)
    for name,value in lock['weights'].items():assert digest(OUT/name)==value
    choice=json.loads((OUT/'recommendation.json').read_text())
    assert choice['study_sha']==digest(OUT/'study-lock.json')
    source=json.loads((OUT/'sources.json').read_text())
    native=source['frozen_native']
    assert digest(ROOT/native['checkpoint'])==native['checkpoint_sha256']
    assert digest(ROOT/'Corrector-no-gt/models/nnfree_s20_seed42_r1.pt')==source['corr_weights']
    for collection in ('weights318','detach318','original_directs'):
        for name,value in source[collection].items():assert digest(LONG/name)==value
    assert set(source['short_extra_native_splits'])=={'train'}
    roles=[set(files) for files in source['splits'].values()]
    assert len(set.union(*roles))==sum(map(len,roles))
    assert all(source['duplicate_7575_0_equals_6300_0'].values())
    trials=[]
    for method in TRAINED:
        for seed in SEEDS:
            g=pd.read_csv(OUT/f'{method}-{seed}.csv')
            ck=torch.load(OUT/f'{method}-{seed}.pt',map_location='cpu')
            assert int(ck['step'])==int(g.loc[g.mse.idxmin(),'step'])
            trials.append(dict(model=method,seed=seed,step=ck['step'],checks=len(g),mse=g.mse.min()))
    pd.DataFrame(trials).to_csv(OUT/'selected-checkpoints.csv',index=False)
    prior=dict(simple='simple',native='native',corr='corr',mean318='trajectory_direct',
               detach318='trajectory_direct_detach',archived_direct='direct_common_closed')
    results=[];batches=[]
    for role in ['fit','selection','historical22','locked12','short_extra']:
        old_role=dict(locked12='assessment',historical22='confirmation').get(role,role)
        cases={(r['file'],r['start']) for r in inventory(role)}
        horizon=200 if role in ('fit','short_extra') else 600
        expected={f'{role}-{k}-{s}.csv.gz' for s in SEEDS for k in BASE+TRAINED+(HIST if s==42 else ())}
        assert expected=={p.name for p in FRAMES.glob(f'{role}-*.csv.gz')}=={p.name for p in BLOCKS.glob(f'{role}-*.csv.gz')}
        for name in sorted(expected):
            path=FRAMES/name;info=tags(path)
            f=pd.read_csv(path);b=pd.read_csv(BLOCKS/name)
            keys=['file','start','channel','block']
            assert len(f)==len(cases)*2*horizon and not f.duplicated(['file','start','channel','lead']).any()
            assert set(f.lead)==set(range(1,horizon+1)) and set(f.channel)=={'u','v'}
            assert set(zip(f.file,f.start))==cases
            f['block']=(f.lead-1)//20+1
            vals=['mse','dyn','increment','truth_power','pred_power']
            block=f.groupby(keys)[vals].mean()
            raw=b.set_index(keys).sort_index()
            assert raw.index.equals(block.index)
            err=(block-raw[vals]).abs().max().max()
            orth=(b.mse-b['mean']-b.dyn).abs().max()
            qq=0.
            for key in [k[:-len('_ref_mse')] for k in b if k.endswith('_ref_mse')]:
                A,Q=b[key+'_A'],b[key+'_Q']
                residuals=[b[key+'_ref_mse']-b.mse-A+Q,A-b[key+'_A_mean']-b[key+'_A_dyn'],Q-b[key+'_Q_mean']-b[key+'_Q_dyn']]
                qq=max(qq,*[v.abs().max() for v in residuals])
            assert max(err,orth,qq)<2e-9,(name,err,orth,qq)
            old_err=None
            if role in ('selection','historical22','locked12') and info['model'] in prior:
                old=np.load(LONG/'leads'/f"{old_role}-20-{prior[info['model']]}-{info['seed']}.npz")
                scores=f[f.lead<=200].set_index(['file','start','channel','lead']).mse
                diffs=[]
                for i,(file,start) in enumerate(zip(old['trajectory'],old['start'])):
                    value=scores.loc[(file,start)].sort_index().to_numpy().reshape(2,200)
                    diffs.append(abs(value-old['mse'][i]).max())
                old_err=max(diffs)
                if old_err>=4e-8:
                    batches.append(reproduce_batch_sizes(role,info['model'],info['seed'],old,scores))
            results.append(dict(**info,rows=len(f),blocks=len(b),failed=int(f.failure.sum()),
                                block_diff=err,orth_diff=orth,gain_diff=qq,old_replay_diff=old_err))
    write_json(OUT/'batch-size-replay.json',batches)
    df=pd.DataFrame(results);df.to_csv(OUT/'audit-panels.csv',index=False)
    entry=json.loads((OUT/'entrypoint-check.json').read_text())
    switch=pd.read_csv(OUT/'switch-decomposition.csv')
    assert len(entry)==14 and all(v['feedback_calls']==30 and v['verified_prefixes']==[20,100,200,400,600] for v in entry)
    pulses=[]
    for path in sorted((OUT/'forks').glob('*.csv.gz')):
        info=tags(path);v=pd.read_csv(path)
        assert not v.duplicated(['file','start','channel','root','offset','arm']).any()
        assert set(v.root)==set(range(1,11))
        counts=v.groupby(['file','start','channel','root','offset']).arm.nunique()
        assert counts.min()==counts.max()==4
        for j,group in v.groupby('root'):assert set(group.offset)==set(range(max(5,10-j)+1))
        q=v[v.arm=='dynamic']
        if info['model']=='mean318':assert q.gain.abs().max()<2e-9
        pulses.append(dict(**info,rows=len(v),failures=int(v.failed.sum())))
    assert len(switch)==len(pulses)==39
    write_json(OUT/'audit.json',dict(weight_files=len(lock['weights']),trained_trials=len(trials),score_panels=len(df),
        frame_rows=int(df.rows.sum()),block_rows=int(df.blocks.sum()),failures=int(df.failed.sum()),fork_rows=sum(r['rows'] for r in pulses),
        fork_failures=sum(r['failures'] for r in pulses),max_block_reduction=float(df.block_diff.max()),
        max_orthogonal_decomposition=float(df.orth_diff.max()),max_gain_identity=float(df.gain_diff.max()),
        max_archival_replay=float(df.old_replay_diff.max()),entrypoint_methods=len(entry),prefixes=[20,100,200,400,600],
        max_switch_closure=float(switch.max_file_closure.max())))
if __name__=='__main__':check()
