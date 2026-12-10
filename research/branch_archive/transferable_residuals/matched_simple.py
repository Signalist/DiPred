"""Compare the independently frozen long-trained SimpleRes with the exact registered forecasts."""
import argparse
from pathlib import Path
import pandas as pd
from campaign_tables import paired
from score_path_controls import run
ROOT=Path(__file__).parent

def compare(phase):
    run(phase)
    p=pd.read_csv(ROOT/f'{phase}_path_leads.csv.gz')
    d=pd.read_csv(ROOT/f'{phase}_registered_leads.csv.gz')
    z=pd.read_csv(ROOT/f'{phase}_global_leads.csv.gz')
    t=pd.concat([p[p.arm.isin(['simple_refit','simple','native','linear','strong'])],d[d.arm.str.match(r'^(learned_risk|no_backtest)_')],z[z.arm.str.match(r'^full_')]])
    t['arm']=t.arm.str.replace(r'_\d+$','',regex=True)
    output=[]
    for dom,g in t.groupby('split'):
        for seg,s in [('all',g),('first',g[g.lead==1]),('first5',g[g.lead<=5]),('last5',g[g.lead>15])]:
            for m in (('mse','dynamic','mean_field','lag1','lag4') if seg=='all' else ('mse',)):
                a=s.groupby(['file','arm'])[m].mean().unstack()
                for arm in a:
                    if arm!='simple_refit':output.append(dict(split=dom,metric=m,segment=seg,arm=arm,**paired(a[arm],a.simple_refit)))
    pd.DataFrame(output).to_csv(ROOT/f'{phase}_refit_simple_pairs.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase');compare(parser.parse_args().phase)
