import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from history import ROOT
from state_data import file_hash

def main():
    run=[]
    for ck in sorted(ROOT.glob('*.pt')):
        if ck.stem=='global_lag':continue
        info=torch.load(ck,map_location='cpu');tr=pd.read_csv(ck.with_suffix('.csv'))
        run.append(dict(arm=info['arm'],seed=info['seed'],weights=ck.name,sha256=file_hash(ck),budget=info['budget'],
                selected=info['step'],selected_mse=info['best'],trained_samples=info['budget']*8,
                training_s=float(tr.s.iloc[-1]),final_validation=float(tr.val_mse.iloc[-1])))
    runs=pd.DataFrame(run);runs.to_csv(ROOT/'runs.csv',index=False)
    polarity=[];curves=[]
    for split in ('source','used'):
        context=pd.read_csv(ROOT/f'{split}_past_future.csv').groupby(['domain','file'])[['past_advantage','future_advantage','weight_last']].mean().reset_index()
        for domain,g in context.groupby('domain'):
            p,q=g.past_advantage,g.future_advantage
            polarity.append(dict(domain=domain,files=len(g),same_sign=int((np.sign(p)==np.sign(q)).sum()),last_better_in_past=int((p>0).sum()),
                last_better_in_future=int((q>0).sum()),past_advantage=p.mean(),future_advantage=q.mean(),weight_last=g.weight_last.mean(),
                file_spearman=p.rank().corr(q.rank())))
        raw=pd.read_csv(ROOT/f'{split}_leads.csv.gz')
        f=raw.groupby(['domain','arm','file','seed','lead']).mse.mean().groupby(['domain','arm','file','lead']).mean().groupby(['domain','arm','lead']).mean().reset_index()
        curves.append(f)
    pd.DataFrame(polarity).to_csv(ROOT/'reliability_by_domain.csv',index=False)
    allc=pd.concat(curves);allc.to_csv(ROOT/'curves.csv',index=False)
    arms=['mean','last','old_direct_history','global_lag','backtest_long','kernel_calibrated','kernel_analytic']
    labels=['Observed mean','Last frame','Trained history','Global lag','Prequential lag','Learned covariance','Analytic covariance']
    for domain in ['source_selection','fsi','foil']:
        frame=allc[allc.domain==domain].pivot(index='lead',columns='arm',values='mse').sort_index()
        assert list(frame.index)==list(range(1,21))
        for kind in ('mse','rate'):
            fig,ax=plt.subplots(figsize=(7.5,3),dpi=160)
            for arm,label in zip(arms,labels):
                vals=frame[arm]*1e6 if kind=='mse' else 100*(1-frame[arm]/frame.native)
                ax.plot(frame.index,vals,linewidth=1.5,label=label)
            ax.set(xlim=(1,20),xlabel='Future frame',ylabel='Physical MSE × 10⁶' if kind=='mse' else 'MSE reduction vs Native (%)')
            ax.set_xticks([1,4,8,12,16,20]);ax.grid(alpha=.23);ax.legend(ncol=4,fontsize=6.3,loc='upper center',bbox_to_anchor=(.5,1.23),frameon=False)
            fig.subplots_adjust(left=.12,right=.98,bottom=.2,top=.83)
            fig.savefig(ROOT/f'{domain}_{kind}.png');plt.close(fig)
    manifests={}
    for name in ['source_freeze.json','micro.json','verify.json','source_pairs.csv','used_pairs.csv','runs.csv','timings.csv','reliability_by_domain.csv','curves.csv','source_windows.csv.gz','used_windows.csv.gz','source_leads.csv.gz','used_leads.csv.gz','parts_freeze.json','parts_source_pairs.csv','parts_used_pairs.csv','parts_used_windows.csv.gz','parts_used_leads.csv.gz','parts_source_windows.csv.gz','parts_source_leads.csv.gz','infer.py','readout_parts.py','score_parts.py']:
        manifests[name]=file_hash(ROOT/name)
    (ROOT/'receipt.json').write_text(json.dumps(dict(runs=len(runs),optimizer_updates=int(runs.budget.sum()+100),training_windows=899,source_validation_windows=60,
        training_files=31,source_validation_files=15,backbone_calls_per_history_forecast=0,targets_at_issue=0,datasets_queried=['fit','source_selection','development','historical','confirm (used)','reserve (used)','foil (used)'],
        file_counts_by_domain={r['domain']:r['files'] for r in polarity},outputs=manifests),indent=2)+'\n')
if __name__=='__main__':main()
