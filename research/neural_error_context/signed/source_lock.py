import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from paths import HERE
import torch

def read(tag):
    p=HERE/(tag+'.pt');cur=pd.read_csv(HERE/(tag+'_curve.csv'));c=torch.load(p,map_location='cpu');assert cur['update'].max()==c['steps']
    return dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),arm=c['arm'],seed=c['seed'],budget=c['steps'],update=c['step'],ratios=c['ratios'],score=c['score'])

def lock(group):
    if group=='e1':tags=[f'{a}_42_900' for a in ('signed','square','raw','mispair','gate_only','xonly','direct')];candidate=tags[0]
    elif group=='e2':
        tags=[f'{arm}_{seed}_1800' for arm in ('signed','raw','square','mispair') for seed in (42,7,109)]+[f'{a}_42_1800' for a in ('xonly','gate_only','direct')];candidate='signed_42_1800'
    elif group in ('a2','a2rep'):
        tags=[f'proxy_{a}_42_1200' for a in ('signed','square','raw','mispair','blend','xonly','direct')];candidate=tags[0]
        if group=='a2rep':tags += [f'proxy_{a}_{s}_1200' for a in ('signed','raw','mispair') for s in (7,109)]
    else:raise ValueError(group)
    em={tag:read(tag) for tag in tags};r=np.array(em[candidate]['ratios']);suffix='_'+str(em[candidate]['seed'])+'_'+str(em[candidate]['budget']);prefix='proxy_' if candidate.startswith('proxy_') else ''
    ctrls=['raw','square','mispair','xonly','blend' if prefix else 'gate_only'];gain={a:(1-r/np.array(em[prefix+a+suffix]['ratios'])).tolist() for a in ctrls}
    if prefix:
        good=np.minimum(gain['raw'],gain['mispair']);go=r[0]<=1.02 and (sum(good>.01)>=2 or good[0]>=.02)
    else:
        go=r[0]/min(em[a+suffix]['ratios'][0] for a in ['raw','square'])<=1.02 and max(max(gain['raw']),max(gain['square']))>.01 and max(gain['xonly'])>.01
    d=dict(candidate=candidate,advance=bool(go),models=em,relative_vs=gain,allowed_panels=['confirm','foil','reserve','settings','paired'],selection='whole source validation only')
    p=HERE/(group+'_freeze.json')
    if p.exists() and json.loads(p.read_text())!=d:raise ValueError('freeze changed')
    p.write_text(json.dumps(d,indent=2)+'\n');print('source decision',go,gain,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('group',default='e1',nargs='?');lock(ap.parse_args().group)
