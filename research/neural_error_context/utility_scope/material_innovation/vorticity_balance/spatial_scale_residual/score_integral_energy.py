"""Compare the fitted integrals at matched correction energy using their raw signed terms."""

from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt, verify
from fit_integral_readout import ARMS, DIRECT, OUT, SEED
from score_components import checked
from score_coverage import compare
from score_grouped import grouped_bounds

DEST = OUT.parent/'integral_energy'
METRICS = ['reference_mse','twice_alignment','action_energy','corrected_mse']


def run():
    first = DIRECT/str(SEED)
    verify(OUT)
    main = checked(OUT,'action_leads.csv.gz').query('checkpoint==480')
    direct = checked(first,'action_leads.csv.gz').query('arm=="native_signed"').assign(checkpoint=480)
    raw = pd.concat((main,direct),ignore_index=True)
    keys = ['file','boundary','rate','group','fold','lead']
    assert not raw.duplicated([*keys,'arm']).any() and raw.groupby(keys).arm.nunique().eq(3).all()
    regions = pd.cut(raw.lead,[0,5,15,20],labels=['first5','middle10','last5'])
    raw = raw.assign(block=regions)
    index = [k for k in keys if k!='lead']+['block']
    parts = raw.groupby([*index,'arm'],observed=True)[METRICS].mean()
    energy = parts.action_energy.unstack('arm')
    original = parts.reference_mse.unstack('arm')
    assert np.max(np.ptp(original.to_numpy(),axis=1))<1e-9
    assert energy.gt(0).all().all()
    common = np.exp(np.log(energy).mean(axis=1)).rename('matched_energy')
    data = parts.reset_index().merge(common.reset_index(),on=index,validate='many_to_one')
    data['energy_scale'] = np.sqrt(data.matched_energy/data.action_energy)
    data['matched_alignment'] = data.twice_alignment*data.energy_scale
    data['matched_mse'] = data.reference_mse - data.matched_alignment + data.matched_energy
    squared = data.twice_alignment.clip(0).pow(2)
    data['oracle_mse'] = data.reference_mse-squared/(4*data.action_energy)
    data['lead_count'] = data.block.map({'first5':5,'middle10':10,'last5':5}).astype(int)
    data['domain'] = 'measured'
    data['clock'] = data.rate
    data['label'] = data.arm
    values = [*METRICS,'matched_energy','matched_alignment','matched_mse','oracle_mse']
    w = [*index[:-1],'domain','clock','label']
    full = data.assign(**{n:data[n]*data.lead_count/20 for n in values}).groupby(w,as_index=False)[values].sum()
    tables, comparisons = [], []
    for name, cases in (('full',full), *data.groupby('block',observed=True)):
        files = cases.groupby(['file','group','domain','clock','label'],as_index=False)[values].mean()
        summary = files.groupby(['file','label'])[values].mean().groupby(level='label').mean()
        summary['matched_gain_pct'] = 100*(1-summary.matched_mse/summary.reference_mse)
        summary['oracle_gain_pct'] = 100*(1-summary.oracle_mse/summary.reference_mse)
        summary['original_gain_pct'] = 100*(1-summary.corrected_mse/summary.reference_mse)
        summary['action_energy_pct'] = 100*summary.action_energy/summary.reference_mse
        tables.append(summary.reset_index().assign(region=name))
        for metric in ('corrected_mse','matched_mse','oracle_mse'):
            for ref in ('right_integral','native_signed'):
                bounds,n = grouped_bounds(files,metric,ARMS[0],ref)
                comparisons.extend(dict(row,region=name,metric=metric,reference=ref,groups=n,
                                        group_lo=bounds[0,row['rate']], group_hi=bounds[1,row['rate']]) for row in
                                   compare(files,metric,ARMS[0],ref) if row['domain']!='macro')
    DEST.mkdir(exist_ok=True)
    overview = pd.concat(tables,ignore_index=True)
    overview.to_csv(DEST/'by_region.csv',index=False)
    data.to_csv(DEST/'window_blocks.csv',index=False)
    pd.DataFrame(comparisons).to_csv(DEST/'paired.csv',index=False)
    save_receipt(DEST,'receipt.json',code=sha_file(Path(__file__)),integral=sha_file(OUT/'receipt.json'),
                 direct=sha_file(first/'receipt.json'),new_native_denoises=0,new_confirmation_opened=0)
    print(overview[['region','label','original_gain_pct','action_energy_pct','matched_gain_pct','oracle_gain_pct']]
          .round(5).to_string(index=False),flush=True)


if __name__=='__main__':
    run()
