"""A second legal native query at a half-window offset. Outputs remain 20 frames per issue."""
import argparse
import torch
import numpy as np
import pandas as pd
from .core import Endpoints, OUT, PILOT, ROOT, cases, reference_tape, tapes, dump
from research.physical_state.common_only import apply as shared
from research.physical_state.data import OUT as PRIOR
import json

ARMS=('same_origin','offset','offset_scalar')
def base_field(proto,h,r,b,p):
    weights=json.loads((PRIOR/f'common-only-weights-{proto}.json').read_text())['shared']
    return shared('shared',h,r,b,p,torch.as_tensor(weights,device=h.device))

def feature(ep,h,s,b,kind):
    # Same computational control recomputes native at the original origin.
    if kind=='same_origin':
        query=ep.n(h.contiguous())[:,:,10:]
    else:
        shifted=torch.cat([h[:,:,-10:],s[:,:,:10]],2)
        query=ep.n(shifted.contiguous())[:,:,:10]
    return query-s[:,:,10:]

def pix(x):
    return x.permute(0,3,4,1,2).reshape(-1,x.shape[1]*x.shape[2])

def prediction(s,v,w,kind):
    if kind=='offset_scalar':
        left=torch.zeros_like(v)
        return s+torch.cat([left,v*w[None,:,None,None,None]],2)
    y=pix(v)@w
    return s+y.reshape(len(v),32,64,2,20).permute(0,3,4,1,2)

@torch.no_grad()
def common(proto):
    ep=Endpoints()
    rows_out=[]
    ws={}
    for role in ('fit','selection'):
        seq,rows,pair=tapes(role,proto)
        moments={k:[0,0] for k in ARMS}
        for i in range(0,len(rows),5):
            uv=seq[i:i+5].cuda()
            h=uv[:,:,:20];r=torch.zeros_like(h)
            for j in range(9):
                b,p=pair[i:i+len(h),j].cuda().unbind(1)
                s=base_field(proto,h,r,b,p)
                y=uv[:,:,20*j+20:20*j+40]
                target=y-s
                offset=feature(ep,h,s,b,'offset')
                for kind in ARMS:
                    v=feature(ep,h,s,b,kind) if kind=='same_origin' else offset
                    if role=='fit':
                        if kind=='offset_scalar':
                            moments[kind][0]+=v.double().square().sum((0,2,3,4))
                            moments[kind][1]+=(v.double()*target[:,:,10:].double()).sum((0,2,3,4))
                        else:
                            x=pix(v).double()
                            moments[kind][0]+=x.T@x
                            moments[kind][1]+=x.T@pix(target).double()
                    else:
                        out=prediction(s,v,ws[kind],kind)
                        e=(out-y).double();z=target.double()
                        vals=torch.stack([z.square().mean((1,2,3,4)),e.square().mean((1,2,3,4)),
                            (z-z.mean(2,keepdim=True)).square().mean((1,2,3,4)),(e-e.mean(2,keepdim=True)).square().mean((1,2,3,4))],1)
                        for row,rec in zip(rows[i:i+len(h)],vals.tolist()):rows_out.append([proto,row['file'],row['start'],j+1,kind,*rec])
                h=y if proto=='B' else p
                r=h-b
        if role=='fit':
            for kind,(xx,xy) in moments.items():
                if kind=='offset_scalar':w=xy/xx
                else:w=torch.linalg.solve(xx+.03*xx.diagonal().mean()*torch.eye(20,device='cuda'),xy)
                ws[kind]=w.float()
            torch.save({k:w.cpu() for k,w in ws.items()},OUT/f'overlap-{proto}.pt')
    pd.DataFrame(rows_out,columns=['protocol','file','start','block','arm','ref_mse','mse','ref_dynamic','dynamic']).to_csv(OUT/f'overlap-source-{proto}.csv.gz',index=False)

if __name__=='__main__':
    for p in 'AB':common(p)
