"""Collect frozen source decisions and file-paired seed sensitivity."""
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ref_model import ROOT,make_reference
from fit_state import WEIGHTS
from common import ROOT as REFBASE
from state_data import file_hash,OUT,CHECKPOINT
from wave_model import ROOT as WAVE

def summarize():
    seeds=(42,7,109)
    wins=pd.concat([pd.read_csv(ROOT/f'ref_windows_{s}_nominal.csv.gz') for s in seeds])
    cols=['mse','first','early','late','mean_field','within','lag1','lag4','fluct_corr','pred_fluct','alignment','correction_power']
    f=wins.groupby(['role','reference','arm','file'])[cols].mean().reset_index()
    f.to_csv(ROOT/'ref_e2_files.csv.gz',index=False)
    f.groupby(['role','reference','arm'])[cols].mean().to_csv(ROOT/'ref_e2_summary.csv')
    rows=[]
    for (role,reference),g in f.groupby(['role','reference']):
        for metric in cols[:8]:
            t=g.pivot(index='file',columns='arm',values=metric)
            for comparison in ['boundary_raw','raw_wrapped','bare_boundary','unmodified','difference','native','simple','linear']:
                if comparison not in t:continue
                u,v=t.boundary_law.to_numpy(),t[comparison].to_numpy()
                ix=np.random.default_rng(4206).integers(len(u),size=(10000,len(u)))
                lo,hi=np.quantile(100*(1-u[ix].mean(1)/v[ix].mean(1)),[.025,.975])
                rows.append(dict(role=role,reference=reference,metric=metric,comparator=comparison,n=len(u),wins=int((u<v).sum()),mse_or_metric=u.mean(),baseline=v.mean(),gain=100*(1-u.mean()/v.mean()),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(ROOT/'ref_e2_pairs.csv',index=False)
    allfr=pd.concat([pd.read_csv(ROOT/f'ref_leads_{s}_nominal.csv.gz') for s in seeds])
    source=allfr.query("role=='source_selection' and reference=='direct'")
    foil=pd.read_csv(ROOT/'foil_reference_leads.csv.gz').query("reference=='dipred_direct' and stress=='ordinary'")
    for label,data in [('source',source),('foil',foil)]:
        curves=data.groupby(['arm','file','lead']).mse.mean().groupby(['arm','lead']).mean().unstack(0)
        assert len(curves)==20
        curves.to_csv(ROOT/f'ref_curves_{label}.csv')
        for mode in ['mse','rate']:
            fig,ax=plt.subplots(figsize=(10,4),dpi=120)
            for arm in ['native','simple','unmodified','boundary_raw','boundary_energy','boundary_law']:
                if arm not in curves:continue
                y=curves[arm]*1e6 if mode=='mse' else 100*(1-curves[arm]/curves.native)
                ax.plot(curves.index,y,linewidth=2 if arm=='boundary_law' else 1.2,label=arm)
            ax.set(xlim=(1,20),xticks=[1,4,8,12,16,20],xlabel='Forecast lead (frames)',ylabel='Physical MSE × 10⁶' if mode=='mse' else 'MSE gain vs Native (%)')
            ax.grid(alpha=.23);ax.legend(fontsize=8,ncol=3);fig.tight_layout();fig.savefig(ROOT/f'ref_{label}_{mode}.png');plt.close(fig)
    runs=[]
    for path in sorted(ROOT.glob('ref_*.pt')):
        curve=path.with_suffix('.csv.gz')
        if not curve.is_file():continue
        ck=torch.load(path,map_location='cpu');d=pd.read_csv(curve)
        model=make_reference(ck['arm'])
        assert int(d['update'].max())==ck['budget']
        runs.append(dict(arm=ck['arm'],seed=ck['seed'],checkpoint=path.name,sha256=file_hash(path),source_mse=ck['best'],selected=ck['step'],
            schedule=ck.get('schedule','direct' if ck['arm']=='residual' else 'mixed'),updates=ck['budget'],batch=8,params=sum(q.numel() for q in model.parameters()),
            trainable_params=sum(q.numel() for q in model.parameters() if q.requires_grad),elapsed_seconds=float(d.elapsed.max()),log=curve.name))
    pd.DataFrame(runs).to_csv(ROOT/'ref_runs.csv',index=False)
    data=json.loads((OUT/'cache.json').read_text())
    proof=dict(parent='3e02c4bb65f3f0db9cd9f2c3e24b0f3f37ea9c07',backbone=file_hash(CHECKPOINT),
        direct=file_hash(WEIGHTS/'direct_long_42_best.pt'),normalizer=file_hash(WEIGHTS/'normalization.pt'),simple=file_hash(WEIGHTS/'simple_fit_42_best.pt'),
        short_predictor=file_hash(WAVE/'prefix_local_42.pt'),law_sha=file_hash(ROOT/'ref_local_law.pt'),
        source_caches={k:v['cache'] for k,v in data['splits'].items()},source_splits={k:v['split'] for k,v in data['splits'].items()},
        reference_caches={k:v['cache'] for k,v in json.loads((REFBASE/'inputs.json').read_text()).items()},
        fit_files=31,fit_windows=899,source_files=15,source_windows=60,
        nominal_training='every example uses frozen direct; no augmented forecast',
        new_updates_heads=sum(r['updates'] for r in runs),new_updates_law=1600,new_updates_micro=120,
        checksums={p.name:file_hash(p) for p in ROOT.glob('ref_*.py')},runs=len(runs),
        foil_registry=file_hash(ROOT.parent/'freeze_foil.json'),foil_scores=file_hash(ROOT/'foil_reference_primary.csv'))
    (ROOT/'ref_manifest.json').write_text(json.dumps(proof,indent=2)+'\n')
if __name__=='__main__':summarize()
