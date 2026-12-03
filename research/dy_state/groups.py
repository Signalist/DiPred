"""Aggregate the sufficient statistics first, then form physical-space cosines."""
import argparse

import numpy as np
import pandas as pd

from .common import CFG, OUT

METRICS = ['before','after','direction','energy','net']


def group(protocol, vintage):
    out = OUT/protocol
    source = pd.read_csv(out/f'{vintage}-trajectory-lead.csv.gz')
    rounds = source[(source.src=='Native') & source.dst.str.fullmatch('F[1-4]')]
    round_keys = ['role','seed','arm','dst']
    all_leads = rounds.groupby(round_keys).after.mean().rename('path_mse')
    endpoint = rounds[rounds.lead==20].groupby(round_keys).after.mean().rename('endpoint_mse')
    pd.concat([all_leads,endpoint],axis=1).to_csv(out/f'{vintage}-candidates.csv')
    source['half'] = np.where(source.lead<=10,'1-10','11-20')
    keys = ['role','arm','src','dst']
    for item in ('re','lead','half','file','seed'):
        summary = source.groupby(keys+[item],as_index=False)[METRICS].mean()
        valid = summary[['before','energy']].min(axis=1)>CFG['rms_floor']**2
        summary['cosine'] = (summary.direction/(2*np.sqrt(summary.before*summary.energy))).where(valid)
        summary.to_csv(out/f'{vintage}-by-{item}.csv.gz',index=False)
    trajectories = source.groupby(keys+['file'],as_index=False)[METRICS].mean()
    rows = []
    for ident, points in trajectories.groupby(keys):
        changes = points.net
        total = changes.abs().sum()
        highest_error = points.nlargest(1,'before').index[0]
        rows.append((*ident,len(points),int((changes>0).sum()),changes.median(),
                     changes.abs().max()/total if total else np.nan,
                     points.loc[highest_error,'file'], changes.drop(highest_error).mean()))
    pd.DataFrame(rows,columns=keys+['n','improved','median_net','max_share_abs_net','highest_error_file',
                                    'net_without_highest_error']).to_csv(out/f'{vintage}-concentration.csv',index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('protocol',choices=['same','cross'])
    p.add_argument('vintage',choices=['previous','selected'])
    args = p.parse_args()
    group(args.protocol,args.vintage)
