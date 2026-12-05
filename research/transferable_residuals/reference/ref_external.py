"""Score only the frozen reference models and prespecified positive gain tests."""
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
import torch
from fit_state import device
from state_data import file_hash
from evaluate import metrics
from queries import query
from ref_model import ROOT,load_reference
sys.path.insert(0,str(ROOT.parent))
from external_data import CACHE
from transfer import CACHE as OLD_CACHE

SEEDS=(42,7,109)
KEYS=['mse','first','early','late','mean_field','within','lag1','lag4','pred_fluct','true_fluct','fluct_corr','correction_power','dot','prediction_change_mse']
@torch.inference_mode()
def score(phase):
    device()
    base=ROOT.parent
    if phase=='foil':
        lock=json.loads((base/'freeze_foil.json').read_text())
        registry=json.loads((base/'foil_cache.json').read_text())
        assert registry['freeze']==file_hash(base/'freeze_foil.json')
        assert lock['reservation_sha256']==file_hash(base/'foil_reservation.json')
        assert len(registry['records'])==19 and len({r['group'] for r in registry['records']})==19
        records=registry['records'];cache=CACHE/'foil';prefix='foil_reference'
        required=lock['weights']
    else:
        panel=base.parent/'residual_campaign'
        registry=json.loads((panel/'transfer_cache.json').read_text())
        assert registry['panel']==file_hash(panel/'panel.json') and len(registry['rows'])==24
        records=registry['rows'];cache=OLD_CACHE;prefix='legacy_reference';required={}
    nets={}
    hashes={}
    for arm in ('boundary_law','boundary_raw','boundary_energy'):
        for seed in (SEEDS if arm!='boundary_energy' else [42]):
            name=f'ref_{arm}_{seed}_nominal.pt'
            digest=file_hash(ROOT/name)
            if phase=='foil':assert required['reference/'+name]==digest
            hashes[name]=digest;nets[arm,seed]=load_reference(arm,seed,tag='_nominal')
    wins=[];frames=[]
    for r in records:
        path=cache/r['cache'];assert file_hash(path)==r['sha256']
        p=torch.load(path,map_location='cuda')
        x,y=p['x'],p['y'];m=x.mean(2,keepdim=True)
        meta=[dict(domain=r['domain'],file=r['file'],group=r.get('group',r['file']),origin=o) for o in r['origins']]
        for reference,key in [('dipred_direct','v'),('dipred_native','b'),('fno_native','fno')]:
            original=p[key]
            gains={'ordinary':1.,'gain_135':1.35,'component_gain':x.new_tensor([.75,1.45])[None,:,None,None,None],
                   'time_gain':torch.linspace(.7,1.3,20,device=x.device)[None,None,:,None,None]}
            nominal={k:net(x,original) for k,net in nets.items()}
            for stress,gain in gains.items():
                q=original if stress=='ordinary' else m+gain*(original-m)
                values={k:(nominal[k] if stress=='ordinary' else net(x,q)) for k,net in nets.items()}
                for seed in SEEDS:values['unmodified',seed]=q
                if stress=='ordinary' and reference=='dipred_direct':
                    for nm,k in [('native','b'),('simple','simple'),('linear','linear')]:values[nm,0]=p[k]
                for (arm,seed),pred in values.items():
                    met,curve=metrics(pred,y,q);e=y-q;delta=pred-q
                    n=nominal.get((arm,seed),original)
                    met.update(correction_power=delta.square().mean((1,2,3,4)),dot=(delta*e).mean((1,2,3,4)),
                        prediction_change_mse=(pred-n).square().mean((1,2,3,4)))
                    qs=(query(delta)-query(e)).square()
                    for j in range(6):met[f'query{j+1}_SE']=qs[:,j]
                    arr=torch.stack(list(met.values()),1).cpu().numpy();curves=curve.cpu().numpy()
                    for mm,v,c in zip(meta,arr,curves):
                        ident=dict(**mm,reference=reference,stress=stress,arm=arm,seed=seed)
                        wins.append(dict(**ident,**dict(zip(met,v))))
                        frames.extend(dict(**ident,lead=j+1,mse=mv) for j,mv in enumerate(c))
    out=pd.DataFrame(wins)
    out.to_csv(ROOT/(prefix+'_windows.csv.gz'),index=False)
    fr=pd.DataFrame(frames);fr.to_csv(ROOT/(prefix+'_leads.csv.gz'),index=False)
    cols=KEYS+[f'query{j+1}_SE' for j in range(6)]
    ids=['domain','reference','stress','arm','file']
    per_seed=out.groupby([*ids,'seed'])[cols].mean().reset_index()
    # Identity of seed occurrences checked before averaging: this is a mean of individual scores, not fields.
    assert (per_seed[per_seed.arm.isin(['boundary_raw','boundary_law'])].groupby(ids).seed.nunique()==3).all()
    mean=per_seed.groupby(ids)[cols].mean().reset_index()
    mean['seed']='mean_score';per_seed['seed']=per_seed.seed.astype(str)
    fs=pd.concat([per_seed,mean],ignore_index=True)
    fs.to_csv(ROOT/(prefix+'_files.csv.gz'),index=False)
    table=fs.groupby(['domain','reference','stress','arm','seed'])[cols].mean().reset_index()
    table.to_csv(ROOT/(prefix+'_summary.csv'),index=False)
    comparisons=[]
    for (domain,ref,test,seed),g in fs.groupby(['domain','reference','stress','seed']):
        for metric in ['mse','first','early','late','within','mean_field']:
            t=g.pivot(index='file',columns='arm',values=metric)
            for arm,comp in [('boundary_law','boundary_raw'),('boundary_law','unmodified'),('boundary_raw','unmodified'),('boundary_law','boundary_energy')]:
                if arm not in t or comp not in t:continue
                # The energy control exists only at 42; compare matched-seed scores.
                if comp=='boundary_energy' and seed!='42':continue
                candidate,b=t[arm].to_numpy(),t[comp].to_numpy()
                ix=np.random.default_rng(9816).integers(len(b),size=(10000,len(b)))
                lo,hi=np.quantile(100*(1-candidate[ix].mean(1)/b[ix].mean(1)),[.025,.975])
                comparisons.append(dict(domain=domain,reference=ref,stress=test,seed=seed,metric=metric,arm=arm,comparator=comp,
                    n_files=len(b),wins=int((candidate<b).sum()),candidate=float(candidate.mean()),baseline=float(b.mean()),gain=100*(1-candidate.mean()/b.mean()),lo=lo,hi=hi))
    cp=pd.DataFrame(comparisons);cp.to_csv(ROOT/(prefix+'_pairs.csv'),index=False)
    cp.query("seed=='mean_score' and metric=='mse' and comparator=='boundary_raw'").to_csv(ROOT/(prefix+'_primary.csv'),index=False)
    (ROOT/(prefix+'_receipt.json')).write_text(json.dumps(dict(phase=phase,source_trained=True,files=len(records),starts=sum(len(r['origins']) for r in records),weights=hashes,
        foil_freeze=file_hash(base/'freeze_foil.json') if phase=='foil' else None,
        cache_manifest=file_hash(base/'foil_cache.json' if phase=='foil' else panel/'transfer_cache.json'),
        inputs='X and exactly one q on all heads',interventions=list(gains),aggregation='average origins and seed scores per file, equally weight files; paired bootstrap resamples files'),indent=2)+'\n')
    print(cp.query("seed=='mean_score' and metric=='mse' and comparator=='boundary_raw'")[['domain','reference','stress','gain','lo','hi']].round(2).to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['foil','legacy']);score(p.parse_args().phase)
