"""Write compact cohort and mechanism tables from unrounded raw trajectories."""
import json
import numpy as np
import pandas as pd
from coupled_model import ROOT, CoupledGenerator
from queries import ROOT as OLD


def main():
    all_q=pd.read_csv(ROOT/'coupled_scores.csv')
    selected=all_q[(all_q.subset=='all') & (all_q.method.str.startswith(('mixed_','haarscore','pixelscore')) | all_q.method.isin(['separable','joint','correlated','white','scalar32','scalar_empirical','native']))]
    tab=selected.pivot(index='method',columns='split',values='normalized_crps')
    tab.to_csv(ROOT/'coupled_comparison.csv')
    fm=[]
    for p in ROOT.glob('coupled_*_diagnostics.csv.gz'):
        tab=pd.read_csv(p)
        tab=tab.groupby(['arm','seed','split','file'])[['mean_sample_variance','mean_mse_mc_adjust','std_marginal_pin95','std_coverage95']].mean()
        fm.append(tab.groupby(['arm','seed','split']).mean())
    if fm:pd.concat(fm).sort_index().to_csv(ROOT/'coupled_diag_scores.csv')
    units={}
    for a in ['haar','pixels','haarscorestatic']:
        m=CoupledGenerator(a)
        units[a]=sum(p.numel() for p in m.parameters() if p.requires_grad)
    files=[]
    for p in sorted(ROOT.glob('coupled_*_training.csv')):
        rec=pd.read_csv(p)
        key=p.stem[len('coupled_'):-len('_training')]
        arm,seed=key.split('_')
        score=rec[['source_Q1','source_Q2','source_Q3']].mean(axis=1)
        idx=score.idxmin()
        row=rec.iloc[idx]
        files.append(dict(arm=arm,seed=int(seed),updates=int(rec.step.max()),source_best_step=int(row.step),
                    source_best_score=score.min(),source_nll_at_selected=row.source_nll,seconds=rec.seconds.max(),
                    source_end_score=score.iloc[-1],source_final_nll=rec.source_nll.iloc[-1]))
    pd.DataFrame(files).to_csv(ROOT/'coupled_training_summary.csv',index=False)
    (ROOT/'coupled_capacity.json').write_text(json.dumps(units,indent=2))


if __name__=='__main__':main()
