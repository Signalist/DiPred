"""Physical-field verification with the original assessor's matmul batch shapes."""
import argparse
import numpy as np
import pandas as pd
import torch
from replay import ORDINARY, ALLOWED, INFO
from mix import HERE, REV, ReverseMix, dirs
from issue_reverse import read
from issued import bundle
from train_repair import kind,load_reverse,cache
from observer_field import prepared,output,untile
from ordinary import net as ordinary_net
from fit_state import device

@torch.no_grad()
def run(track):
    device();out=[]
    for role in ALLOWED[:(3 if track=='expanded' else 2)]:
        pack=bundle(role);x,z,y=pack['data'];obs=load_reverse(track)
        for mode in ('signed','persistence','raw','history','ordinary'):
            models={}
            if mode=='ordinary':
                for a in ORDINARY:
                    path=REV/f'{track}_{a}_42_1200.pt'
                    if path.exists():
                        obj=torch.load(path);net=ordinary_net(a).cuda().eval();net.load_state_dict(obj['weights']);models[(a,42)]=net
            else:
                for arm in ('signed','library','mismatch','power','persistence','raw','history'):
                    if kind(arm)!=mode:continue
                    for s in (7,42,109):
                        if (REV/f'{track}_{arm}_{s}_1200_curve.csv').exists():models[arm,s]=read(track,arm,s)
            if not models:continue
            features=cache(role,track,mode)['parts'][0] if mode!='ordinary' else None
            for pair,m in models.items():
                a,s=pair;vals=[];bs=6 if mode=='ordinary' else 10
                for i in range(0,len(x),bs):
                    sl=slice(i,i+bs);xx,zz,yy=[d[sl].cuda() for d in (x,z,y)]
                    if mode=='ordinary':pred=m(xx,zz)
                    else:
                        _,p,b=prepared(xx,zz,obs,mode)
                        pred=output(m,features[sl].cuda(),p,b)
                    vals+=((pred-yy).square().flatten(1).mean(1)).tolist()
                path=REV/f'{track}_{a}_{s}_1200_windows.csv.gz'
                out.append(check(role,a,s,vals,path,pack))
        feat=cache(role,track,'signed')['parts'][0]
        for a in ('ridge','logit','global'):
            m=ReverseMix(track,a);vals=[]
            for i in range(0,len(x),20):
                s=slice(i,i+20);zz=z[s].cuda();c=m.coeff(feat[s].cuda())
                outfield=zz[:,:,0]+untile((dirs(zz)*c[...,None]).sum(-2))
                vals+=(outfield-y[s].cuda()).square().flatten(1).mean(1).tolist()
            out.append(check(role,a,42,vals,HERE/f'{track}_{a}_windows.csv.gz',pack))
        print(track,role,flush=True)
    df=pd.DataFrame(out);df.to_csv(HERE/f'{track}_batchmatched_receipts.csv',index=False)
    print(df.loc[df.max_rel.idxmax()].to_dict(),flush=True)

def check(role,arm,seed,vals,path,pack):
    r=pd.DataFrame(pack['rows']).assign(role=role,mse=vals);tab=pd.read_csv(path);tab=tab[tab.role==role]
    keys=[k for k in INFO if k in r and k in tab]
    j=r[keys+['mse']].merge(tab[keys+['mse']],on=keys,validate='one_to_one');assert len(j)==len(r)==len(tab)
    delta=(j.mse_x-j.mse_y).abs();rel=delta/j.mse_y.clip(lower=1e-12)
    return dict(role=role,arm=arm,seed=seed,n=len(j),max_abs=delta.max(),max_rel=rel.max(),mean_rel=rel.mean())

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('track',choices=['expanded','wake']);run(ap.parse_args().track)
