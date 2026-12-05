import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fine_point import ROOT,FinePoint
from common import ROOT as REFERENCE
from state_data import OUT,file_hash,CHECKPOINT
from fit_state import WEIGHTS,probability

SEEDS=(42,7,109)
METRICS=['mse','first','early','late','mean_field','within','lag1','lag4','fluct_corr','pred_fluct','mean_credit','amplitude_credit','shape_credit']
def annual():
    wins=pd.concat([pd.read_csv(ROOT/f'fine_windows_{s}_long.csv.gz') for s in SEEDS])
    fs=wins.groupby(['seed','split','arm','file'])[METRICS].mean().reset_index()
    fs.to_csv(ROOT/'fine_long_seed_file.csv.gz',index=False)
    f=fs.groupby(['split','arm','file'])[METRICS].mean().reset_index()
    f.groupby(['split','arm'])[METRICS].mean().to_csv(ROOT/'fine_long_summary.csv')
    out=[]
    for split,g in f.groupby('split'):
        for metric in METRICS[:8]:
            tab=g.pivot(index='file',columns='arm',values=metric)
            ix=np.random.default_rng(14085).integers(len(tab),size=(10000,len(tab)))
            for ref in ('native','simple','linear','strong','difference','physical','coarse'):
                x,y=tab.fine.to_numpy(),tab[ref].to_numpy()
                boot=100*(1-x[ix].mean(1)/y[ix].mean(1))
                lo,hi=np.quantile(boot,[.025,.975])
                out.append(dict(split=split,reference=ref,metric=metric,n_files=len(tab),file_wins=int((x<y).sum()),gain=100*(1-x.mean()/y.mean()),lo=lo,hi=hi))
    pd.DataFrame(out).to_csv(ROOT/'fine_long_paired.csv',index=False)
    bands=pd.concat([pd.read_csv(ROOT/f'fine_bands_{s}_long.csv.gz') for s in SEEDS])
    bands.groupby(['split','arm','band','file'])[['base','power','dot','net']].mean().groupby(['split','arm','band']).mean().to_csv(ROOT/'fine_long_band_summary.csv')
    frames=pd.concat([pd.read_csv(ROOT/f'fine_frames_{s}_long.csv.gz') for s in SEEDS])
    assert (frames.groupby(['seed','arm','split','file','origin']).lead.nunique()==20).all()
    curve=frames.groupby(['split','arm','lead','file']).mse.mean().groupby(['split','arm','lead']).mean().reset_index()
    curve.to_csv(ROOT/'fine_long_curves.csv',index=False)
    for split,g in curve.groupby('split'):
        tab=g.pivot(index='lead',columns='arm',values='mse')
        for mode in ('mse','rate'):
            fig,ax=plt.subplots(figsize=(10,4),dpi=120)
            for arm,style in [('native','--'),('simple',':'),('strong','-.'),('difference','-'),('physical','--'),('coarse',':'),('fine','-')]:
                y=tab[arm]*1.e6 if mode=='mse' else 100*(1-tab[arm]/tab.native)
                ax.plot(tab.index,y,style,linewidth=2.3 if arm=='fine' else 1.2,label=arm)
            ax.set(xlim=(1,20),xticks=[1,4,8,12,16,20],xlabel='Forecast lead (frames)',
                   ylabel='Physical MSE × 10⁶' if mode=='mse' else 'MSE gain vs Native (%)')
            ax.grid(alpha=.22)
            ax.legend(ncol=4,fontsize=8)
            fig.tight_layout()
            fig.savefig(ROOT/f'fine_{split}_{mode}.png'); plt.close(fig)

def mechanism():
    pairs={'audit':[('aware_fine','aware_physical'),('aware_fine','aware_coarse'),('fine','static'),
                   ('aware_physical','fine'),('aware_fine','difference'),('aware_physical','difference')],
        'time':[('fine_time','coarse_time'),('fine_time','physical_time'),('fine_time','difference')],
        'probe':[('probe_joint','probe_detached'),('contrast','fine'),('probe_joint','contrast')]}
    rows=[]
    for label,choices in pairs.items():
        d=pd.read_csv(ROOT/f'fine_windows_42_{label}.csv.gz')
        d=d.groupby(['split','arm','file'])[METRICS].mean().reset_index()
        for split,g in d.groupby('split'):
            for metric in METRICS[:8]:
                t=g.pivot(index='file',columns='arm',values=metric)
                ix=np.random.default_rng(14085).integers(len(t),size=(10000,len(t)))
                for a,b in choices:
                    x,y=t[a].to_numpy(),t[b].to_numpy()
                    lo,hi=np.quantile(100*(1-x[ix].mean(1)/y[ix].mean(1)),[.025,.975])
                    rows.append(dict(package=label,split=split,metric=metric,candidate=a,reference=b,
                        n_files=len(t),wins=int((x<y).sum()),gain=100*(1-x.mean()/y.mean()),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(ROOT/'fine_mechanism_paired.csv',index=False)

def main():
    annual()
    mechanism()
    time=pd.read_csv(ROOT/'fine_windows_42_time.csv.gz')
    m=time.pivot(index=['split','file','origin'],columns='arm',values='mean_field')
    maxmean=max((m[k]-m.difference).abs().max() for k in ('fine_time','physical_time','coarse_time'))
    assert maxmean<2e-9
    run=[]
    fitrows=json.loads((REFERENCE/'inputs.json').read_text())['fit']['rows']
    for path in sorted(ROOT.glob('fine_*_steps.csv.gz')):
        d=pd.read_csv(path)
        ck=path.name.removesuffix('_steps.csv.gz')+'.pt' if hasattr(str,'removesuffix') else path.name[:-len('_steps.csv.gz')]+'.pt'
        p=torch.load(ROOT/ck,map_location='cpu')
        final=d.step.max()
        assert int(final)==p['updates']
        net=FinePoint(p['arm'])
        order=np.random.default_rng(p['seed']).choice(len(fitrows),(final,4),p=probability(fitrows))
        run.append(dict(corrector_parameters=sum(q.numel() for q in net.parameters()),
            trainable_parameters=sum(q.numel() for q in net.parameters() if q.requires_grad),
            served_increment_parameters=sum(q.numel() for k,q in net.named_parameters() if not k.startswith('probe.')),
            observed_fit_windows=int(len(np.unique(order))),drawn_windows=int(final*4),arm=p['arm'],seed=p['seed'],run=path.name,updates=int(final),batch=4,fit_windows=p['fit_windows'],
            fit_files=p['fit_files'],best_step=p['step'],best_source_mse=p['val'],checkpoint=ck,sha256=file_hash(ROOT/ck),
            elapsed_seconds=float(d.elapsed.max()),first_encoder_gradient=float(d.loc[d.step==1,'encoder_grad'].iloc[0])))
    pd.DataFrame(run).to_csv(ROOT/'fine_runs.csv',index=False)
    src=json.loads((OUT/'cache.json').read_text())
    ref=json.loads((REFERENCE/'inputs.json').read_text())
    import common,point,state_data,fit_state,evaluate,flow
    used=[common,point,state_data,fit_state,evaluate,flow]
    manifest=dict(parent='1db2baf9cbb73a8ef2a44f10b22ae677fec56bf3',
        source_head_at_verification=subprocess.check_output(['git','-C',str(REFERENCE),'rev-parse','HEAD'],text=True).strip(),
        parent_code={mod.__name__:file_hash(Path(mod.__file__)) for mod in used},
        torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),batch=4,steps=sum(r['updates'] for r in run),
        micro_steps=150,spatial_shape=[32,64],output_frames=20,train_windows=899,fit_files=31,
        sampler=src['sampler'],normalization=src['normalization'],raw_caches={r:v['cache'] for r,v in src['splits'].items()},
        split_hashes={r:v['split'] for r,v in src['splits'].items()},reference_caches={r:v['cache'] for r,v in ref.items()},
        direct_weights=file_hash(WEIGHTS/'direct_long_42_best.pt'),direct_normalizer=file_hash(WEIGHTS/'normalization.pt'),
        backbone=file_hash(CHECKPOINT),max_per_window_mean_mse_change_centered_model=maxmean,
        weights={r['checkpoint']:r['sha256'] for r in run},code={f.name:file_hash(f) for f in ROOT.glob('fine_*.py')})
    (ROOT/'fine_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
if __name__=='__main__': main()
