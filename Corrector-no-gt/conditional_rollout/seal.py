"""Record immutable inference assets and preregistered endpoints before accessing new flow targets."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import ROOT,OUT,WEIGHTS,digest,save,dataset
from . import adapt,defect
from .evaluate import DEV_ARMS,DIRECT,COMMON
from long_piv import backbone
from flow import CHECKPOINT,PROTOCOL

CHOICES=('state','lead','fixed','single','blend','adapt','adaptlead','adaptfixed','adaptblend','transport','translead','transfixed','tied')
BASE=('native','archive','unrolled','ls4','last','initial_mean','climate','clock',*DIRECT)
CORE=('mean200','tail200','mean800')
PERIODS={'first20':(0,1),'mean200':(0,10),'tail200':(8,10),'mean400':(0,20),'tail400':(18,20),
         'mean800':(0,40),'tail800':(38,40),'mean1200':(0,60),'tail1200':(58,60)}

def dev_scores():
    rows=[]
    for file in sorted(OUT.glob('scores_dev_fno_*.npz')):
        seed=int(file.stem.split('_')[3]);d=np.load(file)
        for j,a in enumerate(d['arms']):
            for span,(lo,hi) in PERIODS.items():
                v=d['windows'][:,j,lo:hi,0].mean(1)
                for re,x in pd.Series(v,index=d['re']).groupby(level=0).mean().items():
                    rows.append(dict(arm=a,seed=seed,re=re,span=span,mse=x))
    v=pd.DataFrame(rows).groupby(['arm','seed','re','span']).mse.mean().reset_index()
    s=v.groupby(['arm','span']).mse.mean().unstack()
    ratio=s/s.loc['native']
    ratio['selection_risk']=.45*ratio.mean200+.40*ratio.tail200+.15*ratio.mean800
    assert all((v[v.arm==a].groupby(['seed','span']).size()==12).all() and v[v.arm==a].seed.nunique()==3 for a in CHOICES)
    v.to_csv(OUT/'development_by_re.csv.gz',index=False)
    ratio.sort_values('selection_risk').to_csv(OUT/'development_rank.csv')
    return ratio.loc[list(CHOICES),'selection_risk'].idxmin()

def assets():
    paths=list(ROOT.glob('*.py'))+list(WEIGHTS.glob('*'))+[OUT/'roles.json',ROOT/'PROTOCOL.md',ROOT/'DECISIONS.md']
    for name in ['results/freeze.json','portable.py','vendor/fourier2d.py','backbone.py','correction.py','equal_energy.py','io_data.py','evaluate.py','SHA256SUMS']:
        paths.append(ROOT.parent/'long_piv'/name)
    paths.extend([ROOT.parent/'residual_evolution'/'score.py',ROOT.parent/'residual_evolution'/'SHA256SUMS',ROOT.parent/'flow.py'])
    for d in ['cylinder','naca']:
        for seed in [7,42,109]:paths.append(backbone.path(d,seed))
    # Reporting code and metadata can be extended after registration; include named release dependencies.
    paths=[p for p in paths if p.parent!=ROOT or p.suffix!='.py' or p.stem in
           ('data','center','memory','policy','train','source','rate','adapt','defect','evaluate','seal','background','probe')]
    items={str(p.relative_to(ROOT.parent)):digest(p) for p in paths}
    items['legacy_checkpoint']=digest(CHECKPOINT);items['legacy_protocol']=digest(PROTOCOL)
    return dict(sorted(items.items()))

def create():
    selected=dev_scores()
    assert selected in adapt.MODES or selected in defect.MODES,selected
    controls=['state','adapt','adaptfixed','adaptblend','level','clockonly','sym','openfit',
              'transport','transfixed','translead','tied','translevel','transsym','transclock']
    interventions=['reverse_prefix','shuffle_prefix','same_level','same_clock','same_sym','within_reverse',
                   'within_shuffle','block','locked','reset','nofeedback','signminus','unconditional']
    if selected in defect.MODES:interventions+=['no_anomaly','no_defect']
    full=list(dict.fromkeys([*BASE,selected,*controls,*interventions]))
    transfer=list(dict.fromkeys([*BASE,selected,'adaptblend','openfit','transsym','same_level','same_sym',
                                 'block','locked','within_reverse','unconditional','nofeedback']))
    cfg=dict(parent='bf0fac0bcc614c9518d26d3cad91bd85574db9f2',prior_registration='5d62bec',
             selected=selected,arms={'fno':full,'dipred':[*transfer,'legacy_center'],'naca_fno':transfer},
             endpoints=['mean200','tail200'],extension=list(PERIODS),seeds=[7,42,109],starts='roles.json',
             source_roles=['fit','dev'],confirmation=['new_cylinder','new_foil','new_fsi','new_controlled_cylinder'],
             family={'new_cylinder':['fno','dipred','naca_fno'],'new_foil':['fno'],
                     'new_fsi':['fno'],'new_controlled_cylinder':['fno']},
             common=list(COMMON),bootstrap=8000,seed_bootstrap=7181,assets=assets())
    save(OUT/'freeze.json',cfg);(OUT/'freeze.sha256').write_text(digest(OUT/'freeze.json')+'\n')
    print(selected,len(full),len(cfg['assets']),digest(OUT/'freeze.json'),flush=True)

def verify():
    p=OUT/'freeze.json';assert digest(p)==(OUT/'freeze.sha256').read_text().strip()
    cfg=json.loads(p.read_text());assert cfg['assets']==assets()
    return cfg

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['create','verify']);args=p.parse_args()
    create() if args.action=='create' else verify()
