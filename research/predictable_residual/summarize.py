"""Report paired trajectory effects, averaging seeds within each physical file."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .records import read_stats

from research.residual_research.aggregate import paired


def assemble(directory):
    frame = read_stats(directory,'attribution')
    metadata = pd.read_json(directory/'coverage.json')[['file','group','re','aoa']]
    native = frame[frame.arm == 'M0']
    frame = pd.concat([frame, *[native.assign(seed=seed)
                                for seed in sorted(frame.seed.unique()) if seed != native.seed.iloc[0]]])
    field = frame.query("dimension == 'field'").drop(columns=['dimension','group'])
    metadata['group'] = metadata.group.astype(str)
    field = field.merge(metadata, on='file', validate='many_to_one')
    l2 = pd.read_csv(directory/'relative_l2.csv')
    l2 = pd.concat([l2, *[l2[l2.arm=='M0'].assign(seed=seed)
                          for seed in sorted(l2.seed.unique()) if seed != native.seed.iloc[0]]])
    l2 = l2.groupby(['arm','seed']).relative_l2.mean()
    data = []
    for (arm, seed), group in field.groupby(['arm','seed']):
        row = group[['mse','r2','two_A','Q']].mean().to_dict()
        data.append(dict(arm=arm, seed=seed, relative_l2=l2.loc[arm,seed],
                         rho=row['two_A']/max(2*np.sqrt(row['r2']*row['Q']), 1e-30), **row))
    pd.DataFrame(data).to_csv(directory/'seeds.csv',index=False)
    dims = frame.groupby(['arm','dimension','group','channel','lead'])[['mse','r2','two_A','Q']].mean().reset_index()
    dims['rho'] = dims.two_A/(2*(dims.r2*dims.Q).pow(.5)).clip(lower=1e-30)
    dims['gain_pct'] = 100*(1-dims.mse/dims.r2)
    dims.to_csv(directory/'grouped_attribution.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    conditions = field.groupby(['arm','group','re','aoa'])[['mse','r2','two_A','Q']].mean().reset_index()
    conditions['gain_pct'] = 100*(1-conditions.mse/conditions.r2)
    conditions.to_csv(directory/'conditions.csv',index=False)
    grouped = field.groupby(['file','arm','lead']).mse.mean().unstack('arm')
    outcomes = []
    for ref in ('M0','M1','M2','M3','M4','M5','amplitude','phase'):
        for arm in grouped:
            if arm == ref:
                continue
            for lead in (0,*range(1,21)):
                subset = (grouped.xs(lead,level='lead') if lead else grouped.groupby('file').mean())
                means = subset[[ref,arm]].mean()
                a, b = (subset[name].to_numpy() for name in (ref,arm))
                effect, lo, hi = paired(a,b)
                rng = np.random.default_rng(23089)
                draws = rng.integers(len(b),size=(5000,len(b)))
                mlo,mhi = np.quantile(b[draws].mean(1),(.025,.975))
                outcomes.append(dict(arm=arm, reference=ref, lead=lead, mse=means[arm],
                                     reference_mse=means[ref], mse_lo=mlo, mse_hi=mhi,
                                     gain_pct=effect, lower95=lo, upper95=hi,
                                     improved_tracks=int((b<a).sum()), tracks=len(b)))
    pd.DataFrame(outcomes).to_csv(directory/'paired.csv',index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    assemble(args.directory)


if __name__=='__main__':
    main()
