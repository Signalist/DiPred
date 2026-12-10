"""Pair by physical files, and average seeds within files only when explicitly labelled."""
from pathlib import Path
import numpy as np
import pandas as pd
from combine_data import ROOT
from combine_score import PHASES
from combine_audit import compare
def run():
    seedraw=[];pairs=[]
    for phase in [*PHASES,'sim_validation']:
        p=ROOT/f'exact_replicated_{phase}_windows.csv.gz'
        if not p.is_file():continue
        df=pd.read_csv(p)
        z=df[df.unique].groupby(['split','file','arm'])[['mse','dynamic','first','early','late','lag1','lag4']].mean().reset_index()
        for name in ('exact12','normalized12','A_signed','A_raw','A_generic','A_xonly','A_blend'):
            sub=z[z.arm.str.startswith(name+'_')].copy()
            if sub.empty:continue
            seedraw.extend(sub.assign(phase=phase,family=name).to_dict('records'))
            a=sub.groupby(['split','file']).mean(numeric_only=True).reset_index();a['arm']=name+'_seedmean'
            z=pd.concat([z,a],ignore_index=True)
        for dom,g in z.groupby('split'):
            for metric in ['mse','dynamic','lag1','lag4','early','late','first']:
                t=g.pivot(index='file',columns='arm',values=metric)
                for arm in ('A_signed_42','A_signed_seedmean'):
                    if arm not in t:continue
                    for b in ('S','BIV','exact12_42','exact12_seedmean','normalized12_42','normalized12_seedmean','A_raw_42','A_generic_42','A_xonly_42','A_blend_42'):
                        if b in t:
                            pairs.append(dict(phase=phase,split=dom,metric=metric,arm=arm,base=b,**compare(t[arm].values,t[b].values,np.random.default_rng(61179))))
    pd.DataFrame(seedraw).to_csv(ROOT/'matched_physical_file_seeds.csv.gz',index=False)
    pd.DataFrame(pairs).to_csv(ROOT/'matched_physical_pairs.csv.gz',index=False)
if __name__=='__main__':run()
