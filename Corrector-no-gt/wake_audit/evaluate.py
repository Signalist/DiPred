"""Offline scoring; each forecast is issued before scoring against the future."""
import argparse
import json
from pathlib import Path
import pandas as pd
import torch
from .piv import source_record
from .engines import ROOT,SEEDS,Suite

ARMS=('mean','reference','full','handoff','open','matched_open','small','small_handoff',
      'dmd','harmonic','anchor','linear','local_handoff')
RANDOM={'full','handoff','open','matched_open','small','small_handoff'}
SPANS=((1,20),(1,200),(161,200),(1,400),(1,800),(1,980),(961,980),(1,1200),(1161,1200))


def moments(x,y,v):
    base=x.double().mean(2,keepdim=True)
    ok=y.isfinite()
    if not v.isfinite().all():raise ValueError('nonfinite model output')
    a=torch.where(ok,y.double()-base,0)
    b=torch.where(ok,v.double()-base,0)
    n=ok.sum((1,2,3,4)).clamp_min(1)
    def avg(z):return z.sum((1,2,3,4))/n
    point=ok.sum(2).clamp_min(1)
    ba=b.sum(2)/point;aa=a.sum(2)/point
    dc2=(ba.square()*point).sum((1,2,3))/n;cross=(aa*ba*point).sum((1,2,3))/n
    return torch.stack((avg((a-b).square()),avg(a.square()),avg(b.square()),avg(a*b),dc2,cross),1).cpu().numpy()

def score(x,y,ids,suites,arms=ARMS):
    rows=[]
    H=y.size(2)
    for arm in arms:
        for seed,suite in suites.items():
            if arm not in RANDOM and seed!=42:continue
            v,calls=suite.run(arm,x,H)
            for lo,hi in SPANS:
                if hi>H:continue
                mat=moments(x,y[:,:,lo-1:hi],v[:,:,lo-1:hi])
                for r,(mse,truth,change,cross,dc,dcc) in zip(ids,mat):
                    rows.append(dict(**r,seed=seed,arm=arm,lo=lo,hi=hi,mse=mse,truth=truth,change=change,
                                     cross=cross,change_dc=dc,cross_dc=dcc,calls=calls,horizon=H))
    return rows

def external(role,folder,suites,device):
    if role=='sealed':
        from .lock import verify
        verify()
    cfg=json.loads((ROOT/'results/catalog.json').read_text());out=[]
    for r in cfg['files']:
        if r['role']!=role:continue
        x,y,t=source_record(folder/(r['case']+'.npz'),r)
        case=dict(file=r['file'],condition=r['case'],origin=0,cohort=role,**t)
        out+=score(x.to(device),y.to(device),[case],suites)
        print(role,r['case'],flush=True)
    return out

def source(tag,suites,device):
    from complement.data import cases,read
    group=cases(tag);out=[]
    for i in range(0,len(group),4):
        g=group[i:i+4];x=read(g,0,20);y=read(g,20,1200)
        ids=[dict(file=r['file'],condition=r['re'],origin=r['start'],cohort=tag,dt=.005) for r in g]
        out+=score(x.to(device),y.to(device),ids,suites)
    return out

def configure(device):
    torch.set_num_threads(2)
    if device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False

def main(tag,folder,device,modeldir=None,legacy=None):
    configure(device)
    suites={s:Suite(device,s,modeldir=modeldir,legacy=legacy) for s in SEEDS}
    out=external(tag,folder,suites,device) if tag in ('sealed','historical') else source(tag,suites,device)
    df=pd.DataFrame(out)
    if df.duplicated(['cohort','file','origin','seed','arm','lo','hi']).any():raise RuntimeError('duplicate score')
    df.to_csv(ROOT/'results'/f'eval_{tag}.csv.gz',index=False)
    print(tag,len(df),'rows',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag',choices=['forced_dev','forced_test','historical','sealed'])
    p.add_argument('--folder',type=Path);p.add_argument('--device',default='cuda');p.add_argument('--modeldir',type=Path);p.add_argument('--legacy',type=Path)
    a=p.parse_args();main(a.tag,a.folder,a.device,a.modeldir,a.legacy)
