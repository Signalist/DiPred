"""Paired trajectory estimates and curves from physical per-lead errors."""
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import ARMS, CFG, OUT
from ..dy_residual.data import read_json


def with_gains(frame,keys):
    for ref in ('Native','SimpleRes','B-single','noB-single'):
        reference = frame[frame.arm == ref][keys+['mse']].rename(columns={'mse':'reference'})
        frame = frame.merge(reference,on=keys,validate='many_to_one')
        frame['vs_'+ref] = 100*(1-frame.mse/frame.reference)
        frame = frame.drop(columns='reference')
    return frame


def paired_table(by_file,output):
    pairs = []
    for role, part in by_file.groupby('role'):
        matrix = part.pivot_table(index='file',columns='arm',values='mse')
        draws = np.random.default_rng(CFG['bootstrap_seed']).integers(len(matrix),size=(CFG['bootstrap_draws'],len(matrix)))
        for arm in ARMS:
            for ref in ('Native','SimpleRes','B-single','noB-single','B-loop'):
                if arm == ref:
                    continue
                a,b = matrix[arm].values,matrix[ref].values
                low,high = np.percentile(100*(1-a[draws].mean(1)/b[draws].mean(1)),[2.5,97.5])
                pairs.append((role,arm,ref,len(a),100*(1-a.mean()/b.mean()),low,high,int((a<b).sum())))
    pd.DataFrame(pairs,columns='role arm ref trajectories gain low95 high95 wins'.split()).to_csv(output,index=False)


def summarize(protocol):
    out = OUT/protocol
    candidates,oracle = [],[]
    for seed in CFG['seeds']:
        receipt = read_json(out/str(seed)/'training.json')
        oracle.append((seed,'stage-A',receipt['stage_A_oracle_mid_mse']))
        for arm,r in receipt['methods'].items():
            for total,mse in [(300,r['early_300']),(600,r['boundary_600'])]+r['candidates']:
                candidates.append((seed,arm,total,mse,total in CFG['candidates'],total==r['selected_step']))
            if 'oracle_mid_mse' in r:
                oracle.append((seed,arm,r['oracle_mid_mse']))
    pd.DataFrame(candidates,columns='seed arm step validation_mse eligible selected'.split()).to_csv(
        out/'validation-history.csv',index=False)
    pd.DataFrame(oracle,columns=['seed','arm','true_endpoint_mid19_mse']).to_csv(out/'oracle.csv',index=False)
    df = pd.read_csv(out/'trajectory-lead.csv.gz')
    lead = df.groupby(['role','seed','arm','lead'],as_index=False).mse.mean()
    lead = with_gains(lead,['role','seed','lead'])
    lead.to_csv(out/'per-frame.csv',index=False)
    by_file = df.groupby(['role','seed','arm','file','re'],as_index=False).mse.mean()
    by_file = with_gains(by_file,['role','seed','file','re'])
    by_file.to_csv(out/'per-trajectory.csv',index=False)
    group = ['role','seed','arm']
    scores = lead.groupby(group,as_index=False).mse.mean().merge(
        lead[lead.lead==20][group+['mse']].rename(columns={'mse':'endpoint'}),on=group)
    pooled = scores.groupby(['role','arm'],as_index=False)[['mse','endpoint']].mean().assign(seed='mean')
    scores = with_gains(pd.concat([scores,pooled]),['role','seed'])
    scores.to_csv(out/'scores.csv',index=False)
    paired_table(by_file,out/'paired.csv')
    paired_table(pd.read_csv(out/'fixed-1200.csv'),out/'fixed-1200-paired.csv')
    curves = lead[lead.role=='assessment'].groupby(['arm','lead']).mse.mean()
    for rate in (False,True):
        fig,ax = plt.subplots(figsize=(10,4),dpi=160)
        for arm in ('Native',*ARMS):
            curve = curves.loc[arm]
            y = 100*(1-curve/curves.loc['Native']) if rate else curve*1e6
            ax.plot(curve.index,y,marker='.',linewidth=1.6,label=arm)
        ax.set(xlabel='Forecast lead',ylabel='Correction vs Native (%)' if rate else 'Physical MSE (×10⁻⁶)',
               xticks=range(1,21),title='Historical cross-Re development' if protocol=='cross' else 'Within-Re held trajectories')
        ax.legend(ncol=3,fontsize=8)
        ax.grid(axis='y',alpha=.22)
        fig.tight_layout()
        fig.savefig(out/('lead-rate.png' if rate else 'lead-mse.png'))
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('protocol',choices=['cross','same'])
    summarize(parser.parse_args().protocol)
