"""Post-confirmation attribution of MSE versus a frozen prefix-mean prediction."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from reliability.backbone import configure
from .data import OUT, SEEDS, cases, read
from .deploy import Forecast
from .facility import process
from .facility_data import CASES


def contributions(x, y, pred, first, last):
    mask = y[:, :, first-1:last].isfinite()
    center = x.double().mean(2, keepdim=True)
    truth = torch.where(mask, y[:, :, first-1:last].double()-center, 0)
    change = torch.where(mask, pred[:, :, first-1:last].double()-center, 0)
    dims = (1,2,3,4)
    n = mask.sum(dims)
    vals = [truth.square(), change.square(), truth*change, (truth-change).square()]
    return torch.stack([a.sum(dims)/n for a in vals],1).cpu().numpy()


def assess(folder):
    configure()
    stats = []

    def collect(cohort, models, x, y, ids):
        for seed, model in models.items():
            pred = model(x,980 if cohort == 'facility' else 1200)[:,:,:200]
            for lo, hi in ((1,200),(161,200)):
                mat = contributions(x, y, pred, lo, hi)
                for (case,condition,start), (truth,change,cross,mse) in zip(ids,mat):
                    stats.append(dict(cohort=cohort,case=case,condition=condition,start=start,seed=seed,
                                      period=f'{lo}-{hi}',truth=truth,change=change,cross=cross,mse=mse))

    for domain, source in [('station','station_middle'),('forced','forced_test')]:
        models = {s:Forecast(domain,s,'widesmooth') for s in SEEDS}
        source_rows = cases(source)
        for start in range(0,len(source_rows),5):
            group = source_rows[start:start+5]
            ids = [(r['file'],str(r['re']),r['start']) for r in group]
            collect(source,models,read(group,0,20),read(group,20,200),ids)
        if domain == 'forced':
            for case in CASES:
                x,y,_ = process(folder/(case+'.npz'),case)
                collect('facility',models,x,y[:,:,:200],[(case,case,0)])

    data = pd.DataFrame(stats)
    np.testing.assert_allclose(data.truth+data.change-2*data.cross,data.mse,rtol=1e-10,atol=1e-12)
    data.to_csv(OUT/'mean_baseline_trajectories.csv',index=False)
    cols = ['truth','change','cross','mse']
    metrics = data.groupby(['cohort','condition','case','period'])[cols].mean().groupby(level=['cohort','condition','period']).mean()
    prior = pd.read_csv(OUT/'by_re.csv.gz')
    external = pd.read_csv(OUT/'facility_case_scores.csv',dtype={'case':str})
    for (cohort,condition,period), row in metrics.iterrows():
        arms = ['initialmean','widesmooth']
        if cohort == 'facility':
            selector=(external.case==condition)&(external.domain=='forced')&(external.period==period)
            ref=external[selector].groupby('arm').mse.mean()
        else:
            kind='forced' if cohort=='forced_test' else 'station'
            selector=(prior.tag==cohort)&(prior.kind==kind)&(prior.re==float(condition))&(prior.period==period.replace('-','–'))
            ref=prior[selector].set_index('arm').mse
        np.testing.assert_allclose(row[['truth','mse']],ref[arms],rtol=5e-5,atol=1e-10)
    out=metrics.groupby(level=['cohort','period']).mean()
    out['relative_rms']=np.sqrt(out.change/out.truth)
    out['alignment']=out.cross/np.sqrt(out.change*out.truth)
    out['hindsight_scale']=out.cross/out.change
    out['gain_vs_mean']=100*(1-out.mse/out.truth)
    out.to_csv(OUT/'mean_baseline_summary.csv')
    print(out[['relative_rms','alignment','hindsight_scale','gain_vs_mean']].to_string(),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    assess(p.parse_args().folder)
