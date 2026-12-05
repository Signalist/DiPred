import argparse
import gzip
import csv
import time
import json
import numpy as np
import pandas as pd
import torch
from common import load
from fit_state import device,load_split,WEIGHTS,restored
from state_data import file_hash,CHECKPOINT,OUT,unpack,UNIT
from point import Local,ROOT as JOINT
from evaluate import metrics
from scales import energies,BANDS
from fine_point import load_fine,ROOT,fields
from fine_train import PairBank

@torch.inference_mode()
def run(a):
    device()
    simple=restored('simple_fit',42)
    stats=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
    for seed in a.seeds:
        models={k:load_fine(k,seed,tag=a.tag) for k in a.arms}
        diff=Local('difference').cuda().eval()
        suf='' if seed==42 else f'_{seed}'
        diff.load_state_dict(torch.load(JOINT/f'difference{suf}.pt',map_location='cuda')['weights'])
        windows,frames,bands,pairs=[],[],[],[]
        for role in a.roles:
            data,raw=load(role),load_split(role)
            rows=data['rows']
            assert rows==raw['rows']
            bank=PairBank(dict(rows=rows,e=data['e'].cuda().transpose(1,2).contiguous()))
            for j in range(0,len(rows),4):
                sl=slice(j,j+4)
                z,f,v,y=(t[sl].cuda() for t in (data['z'],raw['f'],data['base'],raw['y']))
                e=y-v
                predictions={k:net(z,f) for k,net in models.items()}
                probes={}
                for arm,net in models.items():
                    if arm.startswith('probe_'):
                        pfield,sfield=fields(z,f)
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            _,h=net.from_fields(pfield.half().float(),sfield.half().float())
                            probes[arm]=UNIT*net.probe(h).float().reshape(len(z),20,2,32,64)
                predictions.update(strong=torch.zeros_like(e),native=raw['b'][sl].cuda()-v,simple=raw['b'][sl].cuda()+UNIT*unpack(simple((f-stats['mean'])/stats['scale'])[0])-v,
                    linear=raw['linear'][sl].cuda()-v,difference=diff(z))
                for k,d in predictions.items():
                    met,frame=metrics(v+d,y,v)
                    bval=energies(e,d)
                    torch.testing.assert_close((bval[...,0]+bval[...,1]-2*bval[...,2]).sum(2).float(),frame,atol=2e-9,rtol=1e-4)
                    arrays=torch.stack(list(met.values()),1).cpu().numpy()
                    for i,(r,vals,fs,bs) in enumerate(zip(rows[sl],arrays,frame.cpu().numpy(),bval.cpu().numpy())):
                        ids=dict(split=role,arm=k,seed=seed,**r)
                        windows.append(dict(**ids,**dict(zip(met,vals))))
                        frames.extend(dict(**ids,lead=t+1,mse=value) for t,value in enumerate(fs))
                        for t,vec in enumerate(bs):
                            bands.extend(dict(**ids,lead=t+1,band=b,base=base,dot=dot,power=power,net=2*dot-power) for b,(base,power,dot) in zip(BANDS,vec))
                        if k in models or k=='difference':
                            loss,hit=bank.compute(d[i].transpose(0,1),[j+i])
                            rec=dict(**ids,weighted_hit=float(hit),contrast=float(loss),coverage=bank.coverage)
                            if k in probes:
                                pl,ph=bank.compute(probes[k][i],[j+i])
                                rec.update(probe_weighted_hit=float(ph),probe_contrast=float(pl))
                            pairs.append(rec)
        for name,items in [('windows',windows),('frames',frames),('bands',bands),('matches',pairs)]:
            pd.DataFrame(items).to_csv(ROOT/f'fine_{name}_{seed}{a.suffix}.csv.gz',index=False)
        wins=pd.DataFrame(windows)
        keys=['mse','first','early','late','mean_field','within','lag1','lag4','pred_fluct','true_fluct','fluct_corr','delta_power','mean_credit','amplitude_credit','shape_credit']
        files=wins.groupby(['split','arm','file'])[keys].mean().reset_index()
        table=files.groupby(['split','arm'])[keys].mean()
        table.to_csv(ROOT/f'fine_metrics_{seed}{a.suffix}.csv')
        print('seed',seed,table.mse.unstack()*1.e6,flush=True)
        out=[]
        for split,g in files.groupby('split'):
            for key in keys[:8]:
                b=g.pivot(index='file',columns='arm',values=key)
                ix=np.random.default_rng(14085).integers(len(b),size=(5000,len(b)))
                for k in models:
                    for ref in ('native','simple','linear','strong','difference','physical','fine','coarse','magnitude'):
                        if ref not in b or ref==k:continue
                        x,y=b[k].to_numpy(),b[ref].to_numpy()
                        lo,hi=np.quantile(100*(1-x[ix].mean(1)/y[ix].mean(1)),[.025,.975])
                        out.append(dict(split=split,seed=seed,arm=k,reference=ref,metric=key,nfiles=len(b),
                            gain=100*(1-x.mean()/y.mean()),wins=int((x<y).sum()),lo=lo,hi=hi))
        pd.DataFrame(out).to_csv(ROOT/f'fine_pairs_{seed}{a.suffix}.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--arms',nargs='+',default=['physical','fine','coarse','unsigned','amplitude','contrast','magnitude'])
    p.add_argument('--roles',nargs='+',default=['source_selection','development','historical'])
    p.add_argument('--tag',default='')
    p.add_argument('--suffix',default='')
    run(p.parse_args())
