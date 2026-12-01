"""Forecast interfaces. Every public call accepts only observed history and a horizon."""
import json
from pathlib import Path
import torch
from torch import nn
from long_piv.vendor.fourier2d import FNO2d
from .analogs import Analog, correction
from .local import fields, harmonic, prefix_dmd, time_matrix

ROOT=Path(__file__).resolve().parent
SEEDS=(7,42,109)
SCHEDULES=((0,0),(1,1),(2,2),(4,4),(4,8),(4,16),(10,20),(20,20),(60,0))


class Operator(nn.Module):
    def __init__(self,small):
        super().__init__()
        width,n,m,fc=(8,2,4,24) if small else (24,4,8,64)
        self.operator=FNO2d([m]*n,[m]*n,width=width,layers=[width]*(n+1),fc_dim=fc,in_dim=42,out_dim=40,pad_ratio=[.1,.1])
        y,x=torch.meshgrid(torch.linspace(-1,1,32),torch.linspace(-1,1,64),indexing='ij')
        self.register_buffer('coordinates',torch.stack((x,y))[None])

    def forward(self,h):
        scale=h.square().sum(1,keepdim=True).mean((2,3,4),keepdim=True).sqrt().clamp_min(1.e-8)
        z=h/scale
        feat=torch.cat((z.flatten(1,2),self.coordinates.expand(len(h),-1,-1,-1)),1)
        delta=self.operator(feat.permute(0,2,3,1)).permute(0,3,1,2).reshape_as(h)
        return (z[:,:,-1:]+delta)*scale


def mix(j,schedule):
    p,m=schedule
    return max(0.,min(1.,(j-p+1)/(m+1)))


def unit(x):
    return x.square().mean((1,2,3,4)).sqrt().clamp_min(1.e-8)


def linear_features(x,r,basis,scale):
    def project(z):
        return z.transpose(1,2).flatten(2) @ basis / (64*scale[:,None,None])
    px=project(x).reshape(len(x),4,5,-1).mean(2).flatten(1)
    pr=project(r).reshape(len(x),-1,20,basis.size(1)).mean(2)
    common=torch.cat((scale.log()[:,None],px),1)
    return torch.cat((common[:,None].expand(-1,pr.size(1),-1),pr),2)


class Suite:
    def __init__(self,device='cuda',seed=42,cfg=None,modeldir=None,legacy=None):
        self.device=torch.device(device);self.seed=seed
        self.home=Path(modeldir or ROOT/'models')
        self.old=Path(legacy or ROOT.parent/'complement/weights')
        self.cfg=cfg if cfg is not None else json.loads((ROOT/'results/selection.json').read_text())
        self.net={};self.assets=set();self.analog=None;self.head=None;self.basis=None;self.linear=None

    def load(self,path):
        self.assets.add(path)
        return torch.load(path,map_location=self.device)

    def network(self,key):
        if key not in self.net:
            small=key=='small'
            path=(self.home if small else self.old)/f'{"small" if small else "fno"}_forced_{self.seed}.pt'
            self.net[key]=Operator(small).to(self.device).eval().requires_grad_(False)
            self.net[key].load_state_dict(self.load(path))
        return self.net[key]

    def query(self,x,H,exclude=None):
        if self.analog is None:
            path=self.old/'analog_forced.pt';self.assets.add(path)
            self.analog=Analog(path,self.device)
        return self.analog.query(x,H,exclude)

    def pod(self):
        if self.basis is None:self.basis=self.load(self.old/'pod_forced.pt')
        return self.basis

    def cheap(self,kind,x,H):
        if kind=='dmd':
            return prefix_dmd(x,H,**self.cfg['dmd'])
        return harmonic(x,H,**self.cfg['harmonic'])

    def readout(self,x,r,innovations,scale):
        if self.head is None:self.head=self.load(self.old/f'release_forced_{self.seed}_open_ordered.pt')
        basis=self.pod()
        def project(z):
            return z.transpose(1,2).flatten(2) @ basis / (64*scale[:,None,None])
        px=project(x)
        q=torch.linspace(-1,1,20,device=x.device);q=q/q.square().mean().sqrt()
        mu=px.mean(1);r0=project(r[:,:,:20]).mean(1);rf=project(r[:,:,140:160]).mean(1)
        seq=torch.stack(innovations,1);last=seq[:,-1]
        tim=torch.linspace(-1,1,len(innovations),device=x.device)
        feat=torch.cat((scale.log()[:,None],mu,(px*q[None,:,None]).mean(1),r0-mu,rf-r0,last.mean(1),
                        seq.mean((1,2)),(last*q[None,:,None]).mean(1),(seq.mean(2)*tim[None,:,None]).mean(1)),1)
        fit=self.head
        z=((feat-fit['mu'])/fit['std']).clamp(-4,4)
        z=torch.cat((torch.ones_like(z[:,:1]),z),1)
        c=torch.einsum('bp,ptk->btk',z,fit['coef'])
        c=c.clamp(-fit['limit'],fit['limit'])*fit['shrink']
        return fields(((c @ basis.T)*(64*scale[:,None,None])).repeat_interleave(20,1),x)

    @torch.inference_mode()
    def run(self,arm,x,H,schedule=None,exclude=None):
        if H<20 or H>1200 or H%20 or tuple(x.shape[1:])!=(2,20,32,64):
            raise ValueError('expected N×2×20×32×64 and a multiple-of-20 horizon in [20,1200]')
        if arm=='mean':return x.mean(2,keepdim=True).expand(-1,-1,H,-1,-1),0
        if arm in ('dmd','harmonic'):return self.cheap(arm,x,H),0
        if arm in ('full','small'):
            net=self.network(arm);history=x;blocks=[]
            for _ in range(H//20):
                history=net(history.contiguous());blocks.append(history)
            return torch.cat(blocks,2),len(blocks)
        query=self.query(x,H,exclude)
        r=query[0]
        if arm=='reference':return r,0
        if arm=='anchor':return correction(query,**self.cfg['anchor']),0
        if arm=='linear':
            if self.linear is None:self.linear=self.load(self.home/'linear.pt')
            scale=unit(x);basis=self.pod();src=self.linear
            z=linear_features(x,r,basis,scale)
            z=((z-src['mean'][:H//20])/src['std'][:H//20]).clamp(-4,4)
            z=torch.cat((torch.ones_like(z[:,:,:1]),z),2)
            c=torch.einsum('btp,tpk->btk',z,src['coef'][:H//20]).clamp(-src['limit'][:H//20],src['limit'][:H//20])
            return r+fields(((c @ basis.T)*(64*scale[:,None,None])).repeat_interleave(20,1),x),0
        if arm not in ('open','handoff','small_handoff','local_handoff','matched_open'):
            raise ValueError(arm)
        if schedule is None:schedule=(4,4) if arm=='open' else (4,16)
        calls=0;h=x;blocks=[];innov=[];tail=None
        if arm=='local_handoff':local=self.cheap(self.cfg['local_family'],x,H)
        for j in range(H//20):
            g=mix(j,schedule)
            if g>=1:
                blocks.append(r[:,:,20*j:]+(0 if tail is None else tail[:,:,20*j:H]))
                break
            rr=r[:,:,20*j:20*j+20]
            if arm=='local_handoff':b=local[:,:,20*j:20*j+20]
            else:
                b=self.network('small' if arm=='small_handoff' else 'full')(h.contiguous());calls+=1
            v=b+g*(rr-b);blocks.append(v)
            h=b if arm in ('open','matched_open') else v
            if arm=='open' and H>160:
                sc=unit(x)
                innov.append((b-rr).transpose(1,2).flatten(2) @ self.pod()/(64*sc[:,None,None]))
                if j==7:tail=self.readout(x,r,innov,sc)
        return torch.cat(blocks,2),calls
