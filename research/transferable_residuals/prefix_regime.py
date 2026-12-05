"""Use only observed frames to predict the scope of learned versus empirical history weighting."""
import argparse
import json
import pandas as pd
import torch
from campaign_tables import paired
from external_data import ROOT,CACHE
from state_data import file_hash
from fit_state import device

@torch.inference_mode()
def run(ph):
    device();out=[]
    for r in json.loads((ROOT/f'{ph}_cache.json').read_text())['records']:
        path=CACHE/ph/r['cache'];assert file_hash(path)==r['sha256']
        x=torch.load(path,map_location='cuda')['x'];er=[]
        for cut in (10,12):
            short=x[:,:,:cut];target=x[:,:,cut:cut+8]
            er.append(torch.stack([(a-target).square().mean((1,2,3,4)) for a in (short.mean(2,keepdim=True),short[:,:,-1:])],1))
        score=torch.stack(er).mean(0)
        for o,vals in zip(r['origins'],score.tolist()):out.append(dict(split=r['domain'],group=r['group'],file=r['file'],origin=o,mean_mse_x=vals[0],last_mse_x=vals[1],last_wins_on_prefix=vals[1]<vals[0]))
    state=pd.DataFrame(out)
    state.to_csv(ROOT/f'{ph}_observed_regime.csv',index=False)
    scores=pd.read_csv(ROOT/f'{ph}_registered_leads.csv.gz')
    scores['arm']=scores.arm.str.replace(r'_\d+$','',regex=True)
    cols=['split','file','origin']
    scores=scores[scores.arm.isin(['learned_risk','no_backtest','empirical','last','mean','simple','biv','strong'])].groupby([*cols,'arm'])[['mse','dynamic']].mean().reset_index().merge(state,on=cols,validate='many_to_one')
    radii=pd.read_csv(ROOT/f'{ph}_radius_windows.csv')
    scores=scores.merge(radii[radii.arm=='measured'].rename(columns={'domain':'split'})[[*cols,'flag']],on=cols,validate='many_to_one')
    scores['mode']=scores.split.str.split('_',n=1).str[0] if ph=='paired' else 'real'
    results=[]
    for (mode,flag,last),d in scores.groupby(['mode','flag','last_wins_on_prefix']):
        for metric in ('mse','dynamic'):
            table=d.groupby(['split','file','arm'])[metric].mean().unstack()
            for b in ('no_backtest','empirical','last','mean','simple','biv'):
                results.append(dict(mode=mode,reference_flag=flag,persistence_wins_on_X=last,metric=metric,base=b,origins=d[cols].drop_duplicates().shape[0],**paired(table.learned_risk,table[b])))
    pd.DataFrame(results).to_csv(ROOT/f'{ph}_observed_regime_pairs.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase');run(p.parse_args().phase)
