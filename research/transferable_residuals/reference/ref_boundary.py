"""Normalize the forecast using signed spatial agreement at the observed boundary."""
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from ref_model import UNIT,ROOT
from ref_law import LocalLaw,law_load
from ref_train import dataset
from fit_state import device,probability

def anchor(x,q,pred1):
    m=x.mean(2,keepdim=True)
    direction=q-m
    first=direction[:,:,0];target=pred1-m[:,:,0]
    cov=(first*target).mean((-1,-2),keepdim=True)
    power=first.square().mean((-1,-2),keepdim=True)
    gain=(cov/power.clamp_min(1.e-10)).unsqueeze(2)
    return m+gain*direction,gain

@torch.inference_mode()
def probe():
    device();law=law_load().cuda();rows=[]
    coefs={}
    for role in ['fit','source_selection']:
        d=dataset(role)
        x=d['x'];v=d['refs']['direct'];y=d['y']
        p=torch.tensor(probability(d['rows']),device='cuda',dtype=torch.float)
        first=law(x[:,:,-3],x[:,:,-2],x[:,:,-1]);m=x.mean(2,keepdim=True)
        for fam,q in d['refs'].items():
            for k,field in [('last',x[:,:,-1]),('law',first)]:
                a,gain=anchor(x,q,field)
                signal=a-m
                if role=='fit' and fam=='direct':
                    e=y-m
                    coefs[k]=((p@(e*signal).mean((2,3,4)))/(p@signal.square().mean((2,3,4))).clamp_min(1.e-12))[None,:,None,None,None]
                forecasts=dict(raw=q,anchor=a,calibrated=m+signal*coefs[k])
                for read,pred in forecasts.items():
                    curve=(pred-y).square().mean((1,3,4))
                    stats=torch.stack((curve.mean(1),curve[:,0],curve[:,:5].mean(1),curve[:,-5:].mean(1),gain.flatten(1)[:,0],gain.flatten(1)[:,1]),1).cpu().numpy()
                    rows.extend(dict(role=role,ref=fam,arm=k,head=read,**row,**dict(zip(('mse','first','early','late','gain_u','gain_v'),vals))) for row,vals in zip(d['rows'],stats))
    d=pd.DataFrame(rows);d.to_csv(ROOT/'ref_boundary_probe_windows.csv.gz',index=False)
    g=d.groupby(['role','ref','arm','head','file'])[['mse','first','early','late','gain_u','gain_v']].mean().groupby(['role','ref','arm','head']).mean()
    g.to_csv(ROOT/'ref_boundary_probe.csv');print((1e6*g.loc['source_selection','mse'].unstack()).round(3))
if __name__=='__main__':probe()

def affine_coordinate(x,q,pred1,mode):
    # Spatial samples identify an affine map. Truncate singular directions with a relative cutoff.
    m=x.mean(2,keepdim=True)
    d=(q-m).double().flatten(3)
    first=d[:,:,0]
    target=(pred1-m[:,:,0]).double().flatten(2)
    qm=first.mean(-1,keepdim=True);pm=target.mean(-1,keepdim=True)
    u=first-qm;v=target-pm
    cov=u@u.transpose(1,2)/u.shape[-1]
    values,axes=torch.linalg.eigh(cov)
    valid=values>values[:,-1:].clamp_min(1.e-16)*1.e-6
    iv=values.clamp_min(1.e-16).reciprocal()*valid
    if mode=='covariance':
        vals,vecs=torch.linalg.eigh(v@v.transpose(1,2)/v.shape[-1])
        root=(vecs*vals.clamp_min(0.).sqrt()[:,None,:])@vecs.transpose(1,2)
        invroot=(axes*iv.sqrt()[:,None,:])@axes.transpose(1,2)
        mat=root@invroot
    else:
        inverse=(axes*iv[:,None,:])@axes.transpose(1,2)
        mat=(v@u.transpose(1,2)/v.shape[-1])@inverse
    result=(mat@(d-qm[:,:,None,:]).flatten(2)+pm).reshape_as(q).float()+m
    condition=values[:,-1]/values[:,0].clamp_min(1.e-18)
    return result,valid.sum(1),condition

class BoundaryNet(nn.Module):
    def __init__(self,arm,train_init=False):
        super().__init__();self.arm=arm
        if arm in ('boundary_law','boundary_frame','boundary_affine','boundary_cov'):self.law=law_load() if train_init else LocalLaw().requires_grad_(False)
        self.hist=nn.Conv2d(44,16,3,padding=1)
        self.enc=nn.Sequential(nn.Conv2d(25,32,1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU())
        self.out=nn.Conv2d(32,4,1);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def coordinate(self,x,q):
        m=x.mean(2,keepdim=True)
        if self.arm in ('boundary_affine','boundary_cov','boundary_afflast'):
            if self.arm=='boundary_afflast':p=x[:,:,-1]
            else:
                with torch.no_grad():p=self.law(x[:,:,-3],x[:,:,-2],x[:,:,-1])
            return affine_coordinate(x,q,p,'covariance' if self.arm=='boundary_cov' else 'signed')[0]
        if self.arm in ('boundary_law','boundary_frame'):
            with torch.no_grad():p=self.law(x[:,:,-3],x[:,:,-2],x[:,:,-1])
            if self.arm=='boundary_frame':
                d=q-m
                amp=d.square().mean((-1,-2),keepdim=True).clamp_min(1e-12).sqrt()
                u=d/amp
                a=(u[:,:,0]*(p-m[:,:,0])).mean((-1,-2),keepdim=True).unsqueeze(2)
                return m+a*u
            return anchor(x,q,p)[0]
        if self.arm=='boundary_last':return anchor(x,q,x[:,:,-1])[0]
        if self.arm=='boundary_energy':
            h=(x-m).square().mean((2,3,4),keepdim=True).clamp_min(1e-12).sqrt()
            a=(q-m).square().mean((2,3,4),keepdim=True).clamp_min(1e-12).sqrt()
            return m+(q-m)*h/a
        return q
    def forward(self,x,q):
        m=x.mean(2,keepdim=True)
        base=self.coordinate(x,q)
        hist=(x-m)/UNIT
        z=torch.cat((m[:,:,0]/.1,hist.square().mean(2).sqrt(),hist.flatten(1,2)),1).contiguous(memory_format=torch.channels_last)
        h=F.silu(self.hist(z))
        prev=torch.cat((x[:,:,-1:],base[:,:,:-1]),2)
        lead=torch.linspace(0,1,20,device=x.device)[None,None,:,None,None].expand(len(x),1,20,32,64)
        info=torch.cat([h[:,:,None].expand(-1,-1,20,-1,-1),(base-m)/UNIT,(base-prev)/UNIT,
                        ((x[:,:,-1:]-m)/UNIT).expand_as(q),((x[:,:,-1:]-x[:,:,-5:-4])/UNIT).expand_as(q),lead],1)
        top=self.out(self.enc(info.transpose(1,2).flatten(0,1).contiguous(memory_format=torch.channels_last))).float()
        local,gain=top.split(2,1)
        local=local-F.avg_pool2d(F.pad(local,(1,1,1,1),mode='replicate'),3,1)
        gain=gain.mean((-1,-2),keepdim=True).reshape(len(x),20,2,1,1).transpose(1,2)
        return base+UNIT*local.reshape(len(x),20,2,32,64).transpose(1,2)+gain*(base-m)
