"""Assemble per-node scientific comparisons, scope and trajectory-level replication."""
import json
import pandas as pd
from .common import *

CONTROL={
 'closed_native':'A3-closed','closed_stop2':'closed_native','closed_grad2':'closed_stop2',
 'closed_stop3':'closed_stop2','closed_grad3':'closed_stop3','compact_native':'A3-closed',
 'compact_stop':'compact_native','compact_grad':'compact_stop','split_tied':'A3-closed',
 'split_equal':'split_tied','split_stop':'split_tied','split_dual':'split_equal',
 'support_group':'readout_cum','next_group':'support_group','support_shared':'support_group',
 'next_shared':'support_shared','support_nested':'readout_cum','next_nested':'support_nested'}
NEXT={
 'closed_native':'Match on-policy histories with current supervision.',
 'closed_stop2':'Test true inter-window gradients at fixed two-window exposure.',
 'closed_grad2':'Change to matched three-window, lower-rate pair with longer exposure.',
 'closed_stop3':'Compare against the equal-exposure differentiated rollouts.',
 'closed_grad3':'Check the sign of current and downstream benefits at every cut.',
 'compact_native':'Compare with training on actual corrected inputs.',
 'compact_stop':'Pass future loss through the same bounded readout.',
 'compact_grad':'Retain the smaller model only with a reliable independent advantage.',
 'split_tied':'Test capacity-matched single and independent bounded heads.',
 'split_equal':'Compare the separate model under the same total parameter count.',
 'split_stop':'Check the necessity of future supervision for the state head.',
 'split_dual':'Require a unique benefit over tied, equal-capacity and stopped alternatives.',
 'support_group':'Train the identical update on the next chronological query.',
 'next_group':'Compare simpler shared and cumulative-preserving rules.',
 'support_shared':'Repeat with a future objective at the same dimension.',
 'next_shared':'Isolate shrinkage by nesting the fixed cumulative reference.',
 'support_nested':'Compare the next-query objective with exact unit retention.',
 'next_nested':'Check cumulative benefit against the frozen and fixed-rate references.'}

def run():
    from .summarize import paired
    x=pd.read_csv(RESULTS/'summary.csv').set_index(['task','arm'])
    lock=load(HERE/'protocol/deploy.json');result=[]
    for task in 'AB':
        tr=pd.read_csv(RESULTS/task/'trajectory-seed.csv.gz').groupby(['domain','file','arm']).issued.mean().unstack('arm')
        for item in load(RESULTS/'lineage.json'):
            if item['task']!=task or 'node' not in item:continue
            n=item['node']['name'];ref=CONTROL[n];r=x.loc[task,n]
            ct=paired(tr,n,ref);pr=ct[-1]
            fits=[load(RESULTS/'trials'/task/n/str(seed)/'fit.json') for seed in SEEDS]
            budgets=[{k:f[k] for k in ('seed','trainable','counts','updates','query_blocks','batch_native_calls','extra_native_calls','seconds','peak_mib') if k in f} for f in fits]
            result.append(dict(task=task,node=n,scientific_parent=item['node']['parent'],control=ref,
                hypothesis=item['node']['hypothesis'],dev_J=item['metric'],dev_gate=item['gate'],
                outer_J=r.J,outer_mse=r.mse,paired_vs_control=ct,outer_gain_vs_control=pr['gain'],
                outer_interval=[pr['low'],pr['high']],next_question=NEXT[n],weights=item['weights'],
                status=item['controller'],trial=item['commit'],actual_budget=budgets))
    save(RESULTS/'reflections.json',result)

if __name__=='__main__':run()

