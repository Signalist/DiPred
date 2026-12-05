import json
import numpy as np
import pandas as pd
import torch
from score import ROOT,source_data,external_data,store
from state_data import file_hash
from fit_state import device
from history import features
from readout_parts import restore_parts

@torch.inference_mode()
def main():
    device()
    nets={(arm,s):restore_parts(arm,s) for arm in ('explicit_only','learned_risk') for s in (42,7,109)}
    receipt=dict(preceding_freeze=file_hash(ROOT/'source_freeze.json'),formulation_after_initial_transfer=True,external_scoring='used development panels only; all six neurals were trained and frozen exclusively on source before this comparison',
        code={a:file_hash(ROOT/a) for a in ('readout_parts.py','score_parts.py','PARTS_PROTOCOL.md')},
        weights={f'{a}_{s}.pt':file_hash(ROOT/f'{a}_{s}.pt') for a,s in nets})
    p=ROOT/'parts_freeze.json'
    if p.exists():assert json.loads(p.read_text())==receipt
    else:p.write_text(json.dumps(receipt,indent=2)+'\n')
    ids=['domain','file','arm','seed']
    for label,fn in [('source',source_data),('used',external_data)]:
        wins=[];lead=[]
        for rows,x,y,_ in fn():
            fs=features(x);m=fs[2].expand_as(x)
            for (arm,s),net in nets.items():store(rows,arm,s,net.from_features(fs),y,m,wins,lead)
        w=pd.DataFrame(wins)
        w.to_csv(ROOT/f'parts_{label}_windows.csv.gz',index=False)
        pd.DataFrame(lead).to_csv(ROOT/f'parts_{label}_leads.csv.gz',index=False)
        old=pd.read_csv(ROOT/f'{label}_files.csv.gz');cols=list(old.columns[len(ids):])
        new=w.groupby(ids)[cols].mean().reset_index()
        union=pd.concat((old,new))
        avg=union.groupby(['domain','arm','file'])[cols].mean().reset_index()
        avg.groupby(['domain','arm'])[cols].mean().reset_index().to_csv(ROOT/f'parts_{label}_summary.csv',index=False)
        packed=[]
        for domain,g in avg.groupby('domain'):
            for metric in ('mse','first','early','late','within','lag1','lag4'):
                pivot=g.pivot(index='file',columns='arm',values=metric)
                for a in ('backtest','learned_risk','explicit_only'):
                    for b in ('no_backtest','explicit_only','learned_risk','prequential','mean','last','direct','old_direct_history'):
                        if a==b:continue
                        ca=pivot[a].values;cb=pivot[b].values
                        ix=np.random.default_rng(82314).integers(len(ca),size=(4000,len(ca)))
                        lo,hi=np.quantile(100*(1-ca[ix].mean(1)/cb[ix].mean(1)),[.025,.975])
                        packed.append(dict(domain=domain,metric=metric,arm=a,baseline=b,files=len(ca),wins=(ca<cb).sum(),candidate=ca.mean(),comparator=cb.mean(),gain=100*(1-ca.mean()/cb.mean()),lo=lo,hi=hi))
        pd.DataFrame(packed).to_csv(ROOT/f'parts_{label}_pairs.csv',index=False)
        print(label,(avg[avg.arm.isin(['backtest','no_backtest','learned_risk','explicit_only','prequential'])].groupby(['domain','arm']).mse.mean().unstack()*1e6).round(2).to_string(),flush=True)
if __name__=='__main__':main()
