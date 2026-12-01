"""Prospective transport of the paired donor-clock experiment to a second facility."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .engines import ROOT
from .piv import source_record
from .evaluate import moments,configure
from .clock_factor import Donors

def raw(folder,r,device):
    x,y,t=source_record(folder/(r['case']+'.npz'),r)
    z=torch.cat((x,y),2)[0]
    # The new study must report any missing coverage. Restrict interpolation to each current spatial frame.
    finite=z.isfinite();m=z.nanmean((-1,-2),keepdim=True)
    if not m.isfinite().all():raise ValueError('missing vector component')
    return torch.where(finite,z,m).to(device),finite.to(device),t

def prepare(folder,device):
    configure(device);cases=json.loads((ROOT/'results/catalog.json').read_text())['files']
    files=[];fields=[];scales=[]
    for r in cases:
        if r['role']!='historical':continue
        v,_,_=raw(folder,r,device)
        a=v.transpose(0,1).flatten(1);s=a.square().mean().sqrt()
        files.append(r['file']);fields.append(a/s);scales.append(s)
    data=torch.cat([a[::4] for a in fields]);mu=data.mean(0)
    torch.manual_seed(391);_,_,u=torch.pca_lowrank(data-mu,q=36,center=False,niter=3);u=u[:,:24].contiguous()
    torch.save(dict(files=files,mu=mu.cpu(),basis=u.cpu(),scale=torch.stack(scales).cpu(),
                    codes=torch.stack([(a-mu)@u for a in fields]).half().cpu()),ROOT/'models/tank_donors.pt')

def evaluate(folder,device):
    from .lock import verify
    verify();configure(device)
    bank=Donors(ROOT/'models/tank_donors.pt',(1,2,4),torch.arange(76,200,4),device)
    cat=json.loads((ROOT/'results/catalog.json').read_text())['files'];out=[]
    for r in cat:
        if r['role']!='sealed':continue
        raw_v,finite,t=raw(folder,r,device)
        for stride in (1,2,4):
            origins=(99,159)
            x=torch.stack([raw_v[:,o-19*stride:o+1:stride] for o in origins])
            yy=[]
            for o in origins:
                sl=slice(o+stride,o+201*stride,stride)
                yy.append(raw_v[:,sl].masked_fill(~finite[:,sl],float('nan')))
            y=torch.stack(yy)
            for h,hs in [('index',1),('physical',stride)]:
                nn=bank.match(x,hs)
                for f,fs in [('index',1),('physical',stride)]:
                    v=bank.issue(nn,fs,200)
                    for span,ix in [('frame200',np.arange(1,201)),('tail200',np.arange(161,201)),('common_20s',np.arange(4,201,4)//stride)]:
                        ix=torch.tensor(ix-1,device=device)
                        for o,vals in zip(origins,moments(x,y.index_select(2,ix),v.index_select(2,ix))):
                            out.append(dict(file=r['file'],condition=r['case'],origin=o,stride=stride,history=h,future=f,span=span,
                                            mse=vals[0],truth=vals[1],change=vals[2],cross=vals[3],dt=t['dt'],donors=155))
        print('clock',r['case'],flush=True)
    d=pd.DataFrame(out);g=d[d.stride==1].groupby(['condition','origin','span']).mse
    assert (g.max()-g.min()).abs().max()<1e-9
    d.to_csv(ROOT/'results/clock_sealed.csv.gz',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['prepare','evaluate']);p.add_argument('folder',type=Path)
    p.add_argument('--device',default='cuda');a=p.parse_args()
    (prepare if a.task=='prepare' else evaluate)(a.folder,a.device)
