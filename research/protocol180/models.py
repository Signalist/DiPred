"""Physical learned correctors. All adaptive parameters are episode-local."""
import time
import torch
from torch.nn import functional as F
from research.horizon_scale.model import Head
from research.horizon_scale.train import delta as legacy_delta
from .paths import *

def old_path(kind,seed):
    base=SOURCE/'research/horizon_scale/results'
    return base/('A/20/old' if kind=='simple' else 'A-width/20/48')/str(seed)

class Zero:
    def reset(self):pass
    def update(self,*args):pass
    def delta(self,h,b,anchor,state,k):return torch.zeros_like(b)

class Conv(Zero):
    def __init__(self,seed,kind='simple',lr=0.0):
        loc=old_path(kind,seed);r=load(loc/'fit.json')
        assert digest(loc/'best.pt')==r['best']
        self.net=Head(r['arm'],r['width'],20).cuda()
        self.net.load_state_dict(torch.load(loc/'best.pt',map_location='cuda'))
        self.lr=lr;self.initial=None

    def seal(self):
        self.initial={n:v.detach().clone() for n,v in self.net.state_dict().items()}

    def reset(self):
        if self.lr:
            self.net.load_state_dict(self.initial)
            self.opt=torch.optim.AdamW(self.net.parameters(),lr=self.lr)

    def delta(self,h,b,anchor,state,k):
        return legacy_delta(self.net,h,b[:,None])[:,0]

    def update(self,h,b,anchor,state,k,y,z):
        if self.lr:
            with torch.enable_grad():
                loss=((self.delta(h,b,anchor,state,k)-(y-b))/.02).square().mean()
                self.opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(),2);self.opt.step()

def matrix(field):
    return field.permute(0,3,4,1,2).reshape(-1,40)

def unpack(v):
    return v.reshape(-1,32,64,2,20).permute(0,3,4,1,2).contiguous()

class Regression(Zero):
    """Multivariate block residual decoder fitted on trajectory-weighted physical labels."""
    def __init__(self,task,config):
        self.task=task;self.config=config
        self.weights=None;self.gram=None;self.adapt=bool(config.get('adapt'))
        self.use_prefix=bool(config.get('prefix'))
        self.reset()

    def reset(self):
        self.local=None;self.sum_g=None;self.sum_rhs=None

    def features(self,h,b,anchor,state,k):
        cfg=self.config
        # Center temporal contrasts at the issue-time local forecast mean.
        center=b.mean(2,keepdim=True)
        memory=(anchor-center) if self.task=='A' else state[:,:,:20]
        parts=[matrix((h-center)/.02),matrix((b-center)/.02)]
        if cfg.get('memory',True):
            parts.append(matrix(memory/.02))
        if self.use_prefix:
            # Same full B/R prefix available to the direct learner and online solver.
            n=len(h); past=state[:,:,20:].reshape(n,2,-1,2,20,32,64)
            if past.shape[2]:
                summary=past.mean(2).reshape(n,2,2,4,5,32,64).mean(4)
            else:
                summary=h.new_zeros(n,2,2,4,32,64)
            parts.append(summary.permute(0,4,5,1,2,3).reshape(-1,16)/.02)
        if cfg.get('stencil'):
            # Learn spatial transport from temporal contrasts in the observed anchor
            # or refreshed H. Sixteen temporal features have four spatial neighbours.
            obs=anchor if self.task=='A' else h
            contrasts=(obs-obs.mean(2,keepdim=True)).reshape(len(h),2,4,5,32,64).mean(3).reshape(len(h),8,32,64)/.02
            pad=F.pad(contrasts,(1,1,1,1),mode='replicate')
            neighbors=torch.cat((pad[:,:,1:-1,2:],pad[:,:,1:-1,:-2],pad[:,:,2:,1:-1],pad[:,:,:-2,1:-1]),1)
            parts.append(neighbors.permute(0,2,3,1).reshape(-1,32))
        maps=torch.cat((center[:,:,0],h[:,:,-1]-center[:,:,0],h.mean(2)-center[:,:,0]),1)/.02
        pad=F.pad(maps,(1,1,1,1),mode='replicate')
        dx=pad[:,:,1:-1,2:]-pad[:,:,1:-1,:-2];dy=pad[:,:,2:,1:-1]-pad[:,:,:-2,1:-1]
        spatial=torch.cat((maps,dx,dy,torch.ones_like(maps[:,:1])),1)
        parts.append(spatial.permute(0,2,3,1).reshape(-1,spatial.shape[1]))
        x=torch.cat(parts,1)
        # The same number of columns in matched direct and conditional versions.
        if cfg.get('context')=='coherence':
            obs=anchor if self.task=='A' else h
            v=obs-obs.mean(2,keepdim=True)
            rho=(v[:,:,1:]*v[:,:,:-1]).mean((1,2,3,4))/v.square().mean((1,2,3,4)).clamp_min(1e-10)
            mod=rho.repeat_interleave(2048)[:,None]
        else:
            mod=k/8
        return torch.cat((x,x*mod),1)

    def delta(self,h,b,anchor,state,k):
        if self.weights is None:return torch.zeros_like(b)
        w=self.local if self.local is not None else self.weights
        return .02*unpack(self.features(h,b,anchor,state,k)@w)

    def update(self,h,b,anchor,state,k,y,z):
        if not self.adapt or self.weights is None:return
        x=self.features(h,b,anchor,state,k).double()
        target=matrix((y-b)/.02).double()
        g=x.T@x/len(x);rhs=x.T@(target-x@self.weights.double())/len(x)
        self.sum_g=g if self.sum_g is None or self.config.get("latest") else self.sum_g+g
        self.sum_rhs=rhs if self.sum_rhs is None or self.config.get("latest") else self.sum_rhs+rhs
        # Prior metric is estimated on training files only. No carryover between episodes.
        self.local=(self.weights.double()+torch.linalg.solve(self.sum_g+self.gram*self.config['strength'],self.sum_rhs)).float()
