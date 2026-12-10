"""Reconcile submitted scores with independently issued four-window forecasts."""
import numpy as np
import pandas as pd
import torch
from fit_state import load_split
from common import load
from law import ROOT,gaussian,patch
from predict_residual_law import Forecast

@torch.inference_mode()
def main():
    p=pd.read_csv(ROOT/'point_trajectory_seed.csv')
    table=pd.concat([pd.read_csv(ROOT/(t+'_windows.csv.gz')) for t in ['gaussian','region']])
    report=[]
    for role in ['source_selection','development','historical']:
        d=load(role)
        raw=load_split(role)
        ix=slice(0,4)
        x,y=raw['x'][ix].cuda(),raw['y'][ix].cuda()
        for arm in ['joint','separable','independent','regional_scalar','amplitude','coherence']:
            out=Forecast(arm).issue(x)
            score=gaussian(patch(y).mean((1,2,3))-out['region_mean'],out['region_std']).cpu().numpy()
            sub=table.query("arm==@arm and split==@role and refit=='all'").set_index(['file','origin'])
            expect=np.array([sub.loc[(r['file'],r['origin']),'reg_crps'] for r in d['rows'][ix]])
            diff=float(abs(score-expect).max())
            assert diff<4e-7
            report.append(dict(split=role,arm=arm,max_regional_crps_delta=diff))
        assert len(set(r['file'] for r in raw['rows'][ix]))==1
        for a in ['unrestricted','difference']:
            for seed in [42,7,109]:
                result=Forecast(a,seed).issue(x)
                m=(result['point']-y).square().mean().item()
                file=raw['rows'][0]['file']
                expected=p.query('split==@role and file==@file and seed==@seed and segment=="all" and arm==@a').mse.item()
                assert abs(m-expected)<1e-8
                report.append(dict(split=role,arm=a,seed=seed,point_mse_delta=abs(m-expected)))
    pd.DataFrame(report).to_csv(ROOT/'release_replay.csv',index=False)
if __name__=='__main__':main()
