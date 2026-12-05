"""Independent check on opened data only. A target can label opportunity but never choose a forecast."""
import argparse
import numpy as np
import pandas as pd
from combine_data import ROOT
from combine_score import PHASES
from combine_audit import compare

def anchors(track,phase):
    file=ROOT.parent/f'anchor_{track}_{phase}_leads.csv.gz'
    if not file.exists():return None
    f=pd.read_csv(file)
    return f.groupby(['domain','file','origin','arm']).mse.mean().unstack().reset_index().rename(columns={'domain':'split'})

def check(track):
    cells=[];rank=[];nets=[]
    for phase in PHASES:
        p=ROOT/f'extended_matched_{phase}_windows.csv.gz'
        df=pd.read_csv(p)
        w=df.pivot(index=['split','file','origin','unique'],columns='arm',values='mse').reset_index()
        w=w[w.unique].copy()
        w['q_beats_s']=w.BIV<w.spectral_history
        w['q_beats_s_pct']=100*(w.spectral_history-w.BIV)/w.spectral_history
        for (dom,valid),g in w.groupby(['split','q_beats_s']):
            files=g.groupby('file')[['BIV','spectral_history','oracle12_window','oracle_s_q_convex']].mean()
            cells.append(dict(phase=phase,split=dom,q_wins=int(valid),windows=len(g),files=len(files),mse_q=files.BIV.mean(),mse_s=files.spectral_history.mean(),oracle_bank=files.oracle12_window.mean(),oracle_sq=files.oracle_s_q_convex.mean()))
        if phase=='source_selection':key='source_selection'
        else:key=None
        pred=anchors(track,phase)
        if pred is None:continue
        if key:pred['split']=key
        w=w.merge(pred,on=['split','file','origin'],suffixes=('','_a'),validate='one_to_one')
        for name in ('signed_42','amplitude_42','blend_42','power_42','no_support_42','x_only_42'):
            if name not in w:continue
            for (dom,good),g in w.groupby(['split','q_beats_s']):
                n=g.groupby('file')[[name,'spectral_history','BIV','oracle_s_q_convex','stack12']].mean()
                for base in ('spectral_history','BIV','stack12','oracle_s_q_convex'):
                    nets.append(dict(phase=phase,split=dom,q_wins=int(good),arm=name,base=base,**compare(n[name].values,n[base].values,np.random.default_rng(88563))))
        for dom,g in w.groupby('split'):
            a=g.groupby('file').mean(numeric_only=True)
            if len(a)>1 and 'signed_42' in a:
                u=1-a.BIV/a.spectral_history;v=1-a.signed_42/a.spectral_history
                rank.append(dict(phase=phase,split=dom,files=len(a),spearman_file=u.rank().corr(v.rank()),positive_net_files=int((v>0).sum())))
    pd.DataFrame(cells).to_csv(ROOT/'old_oracle_opportunity.csv',index=False)
    pd.DataFrame(nets).to_csv(ROOT/f'old_{track}_opportunity_pairs.csv',index=False)
    pd.DataFrame(rank).to_csv(ROOT/f'old_{track}_opportunity_rank.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('track',choices=['orig','multi']);check(p.parse_args().track)
