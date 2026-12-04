"""Distinguish spatial aging from translation, at matched frame and rank."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from fit_state import device,load_split
from modes import ROOT,flatten_time
from prepare import CACHE,ROLES
from renewal import orthogonal

SPEEDS=(-2.,-1.,0.,.5,1.,1.5,2.,3.)

def warp(fields, dx):
    # [batch,4,2,H,W], [batch,4] offsets. Zero anomaly beyond the observed support.
    n,k,c,h,w=fields.shape
    yy,xx=torch.meshgrid(torch.arange(h,device=fields.device),torch.arange(w,device=fields.device),indexing='ij')
    gx=2*(xx[None,None]-dx[:,:,None,None])/(w-1)-1
    gy=(2*yy/(h-1)-1).expand_as(gx)
    grid=torch.stack((gx,gy),-1).reshape(n*k,h,w,2)
    return F.grid_sample(fields.reshape(n*k,c,h,w),grid,align_corners=True).reshape_as(fields)

def candidates(source,ages,speed):
    dx=ages[None].expand(len(source),-1)*speed
    return warp(source,dx).flatten(2)

@torch.inference_mode()
def main():
    device()
    for role in ROLES:
        data=torch.load(CACHE/(role+'.pt'))
        ix=[i for i,r in enumerate(data['rows']) if role!='fit' or r['origin']==0]
        x=load_split(role)['x'][ix].cuda()
        h=x.mean(2,keepdim=True)
        b,d,y=[data[k][ix].cuda() for k in ('native','direct','truth')]
        nu=y-d
        rows=[]
        for lead in range(12,21):
            t=lead-1
            e=nu[:,:,t].flatten(1)
            for source,lag in [('true_error',1),('true_error',4),('true_error',8),('predicted_correction',4),('observed',0)]:
                if source=='observed':
                    field=(x-h)[:,:,-4:]
                    ages=torch.arange(lead+3,lead-1,-1,device='cuda')
                else:
                    end=t-lag+1
                    field=(nu if source=='true_error' else d-b)[:,:,end-4:end]
                    ages=torch.arange(lag+3,lag-1,-1,device='cuda')
                field=field.transpose(1,2)
                for speed in SPEEDS:
                    q=orthogonal(candidates(field,ages,speed))
                    z=q.double()@e.double()[:,:,None]
                    projected=(z.transpose(1,2)@q.double()).squeeze(1).float()
                    net=(2*e-projected)*projected
                    all_mse=e.square().mean(1)
                    core=net.reshape(len(e),2,32,64)[:,:,:,16:48].mean((1,2,3))
                    metrics=torch.stack([all_mse,net.mean(1),core,e.reshape(len(e),2,32,64)[:,:,:,16:48].square().mean((1,2,3))],1)
                    for i,vals in zip(ix,metrics.cpu().numpy()):
                        rows.append(dict(split=role,**data['rows'][i],lead=lead,source=source,lag=lag,speed=speed,
                                      mse=vals[0],saved=vals[1],interior_saved=vals[2],interior_mse=vals[3]))
        pd.DataFrame(rows).to_csv(ROOT/f'transport_{role}.csv.gz',index=False)
        print(role,len(rows),flush=True)

if __name__=='__main__':
    main()
