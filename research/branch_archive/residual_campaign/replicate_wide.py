"""Third optimizer seed and exact K32 comparisons with original matched noise."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
import budget_fit
from budget_lib import WidthVelocity,restored
from common import legal,load
from fit_state import device,load_split
from fit_transport import prepare
from law import Law
from queries import query
from scoring import empirical_crps
from state_data import file_hash
from transfer import CACHE,ROOT
from transport import draw
from campaign_tables import pairs,subsets

OUT=ROOT/'wide_confirmation'


def fit():
    device();law=Law('separable')
    OUT.mkdir(exist_ok=True)
    # The shared trainer writes optimizer receipts and checkpoints to this directory.
    budget_fit.HERE=OUT
    budget_fit.run('correlated',72,'full',0,4800,prepare('fit',law),prepare('source_selection',law),law,seed=44)


@torch.inference_mode()
def score():
    device();law=Law('separable');qrows=[];prows=[]
    unit=torch.load(ROOT.parent/'conditional_residual_transport/audit_scalar.pt',map_location='cuda')['query_unit']
    nets={42:restored('correlated',72,'full',4800)}
    for seed,folder in [(43,ROOT),(44,OUT)]:
        net=WidthVelocity(72).cuda().eval()
        net.load_state_dict(torch.load(folder/f'budget_correlated_72_full_seed{seed}_4800.pt')['weights'])
        nets[seed]=net
    def score_batch(z,e,meta,rng):
        s=law.scale(z)
        noise=law.sample(s,32,torch.Generator(device='cuda').manual_seed(rng))
        qt=query(e)
        def addq(name,samples):
            qs=query(samples)
            values=(empirical_crps(qs,qt)/unit).cpu().numpy()
            for r,seq in zip(meta,values):
                qrows.extend(dict(**r,arm=name,query=i+1,ncrps=v) for i,v in enumerate(seq))
        def addp(name,err):
            means=err.square().mean((1,2,3,4)).tolist()
            prows.extend(dict(**r,arm=name,mse=val) for r,val in zip(meta,means))
        addq('separable',noise);addp('strong',e)
        for seed,net in nets.items():
            pred=draw(net,z,s,noise,4)
            addq(f'wide_{seed}',pred)
            antithetic=(pred[:16].sum(0)+draw(net,z,s,-noise[:16],4).sum(0))/32
            addp(f'wide_{seed}',e-antithetic)
    for role in ['source_selection','development','historical']:
        d=load(role)
        for j in range(0,len(d['rows']),2):
            sl=slice(j,j+2)
            score_batch(d['z'][sl].cuda(),d['e'][sl].cuda(),[dict(split=role,reference='dipred_direct',**r) for r in d['rows'][sl]],15004+j)
    for j,r in enumerate(json.loads((ROOT/'transfer_cache.json').read_text())['rows']):
        p=CACHE/r['cache'];assert file_hash(p)==r['sha256']
        d=torch.load(p,map_location='cuda')
        for ref in ['dipred_direct','dipred_native','fno_native']:
            b=d['fno'] if ref=='fno_native' else d['b']
            v=d['v'] if ref=='dipred_direct' else b
            score_batch(legal(d['x'],b,v),d['y']-v,[dict(split=r['domain'],reference=ref,file=r['file'],origin=o) for o in r['origins']],30014+j)
    for rows,tag,metric,base in [(qrows,'queries','ncrps','separable'),(prows,'point','mse','strong')]:
        d=pd.DataFrame(rows);d.to_csv(OUT/f'{tag}.csv.gz',index=False)
        average=d[d.arm.str.startswith('wide_')].copy().assign(arm='wide_mean_score')
        d=pd.concat([d,average])
        keys=['split','reference']
        if tag=='queries':
            d=subsets(d);keys.append('subset')
        tab=pairs(d,keys,metric,[(a,base) for a in ['wide_42','wide_43','wide_44','wide_mean_score']])
        tab.to_csv(OUT/f'{tag}_pairs.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['fit','score'])
    (fit if p.parse_args().action=='fit' else score)()
