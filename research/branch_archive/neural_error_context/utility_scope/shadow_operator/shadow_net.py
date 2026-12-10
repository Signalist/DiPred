"""One variable-history, lead-shared neural operator with issue-specific internal gate parameters."""
from torch import nn
from torch.nn import functional as F
import torch,math
ARMS=('adapt','no_update','regression','square','mispair','history','error_weight')
def pool(x):
    sh=x.shape;return F.avg_pool2d(x.reshape(-1,1,*sh[-2:]),4,4).reshape(*sh[:-2],sh[-2]//4,sh[-1]//4)
def up(x):
    sh=x.shape;return F.interpolate(x.reshape(-1,1,*sh[-2:]),scale_factor=4,mode='bilinear',align_corners=False).reshape(*sh[:-2],sh[-2]*4,sh[-1]*4)
def blocks(x):
    n,c,t,j,h,w=x.shape
    return x.reshape(n,c,t,j,h//8,8,w//8,8).permute(0,4,6,1,2,5,7,3).reshape(n,h//8,w//8,-1,j)
def lift(z):
    return z.permute(0,3,1,2).repeat_interleave(8,-2).repeat_interleave(8,-1)[:,None,None]
def as_tile(z):
    return F.avg_pool2d(z,2,2).permute(0,2,3,1).contiguous()

class Shadow(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        self.arm=arm;w=24
        self.enc=nn.Sequential(nn.Conv2d(20,w,3,padding=1),nn.SiLU(),nn.Conv2d(w,w,3,padding=1),nn.SiLU())
        self.prior=nn.Conv2d(w,3,1);nn.init.zeros_(self.prior.weight);nn.init.zeros_(self.prior.bias)
        self.op=nn.Sequential(nn.Conv2d(w+10,w,3,padding=1),nn.SiLU(),nn.Conv2d(w,16,1))
        with torch.no_grad():
            rr=self.op[-1].weight.view(2,8,w,1,1);rr[:,:2]=0;self.op[-1].bias.view(2,8)[:,:2]=0
        self.inner=nn.Sequential(nn.Linear(12,20),nn.SiLU(),nn.Linear(20,3))
        nn.init.normal_(self.inner[-1].weight,std=.025);nn.init.zeros_(self.inner[-1].bias)
        self.step=nn.Parameter(torch.tensor(0.))
        self.native=nn.Sequential(nn.Conv2d(w+8,18,3,padding=1),nn.SiLU(),nn.Conv2d(18,2,1))
        nn.init.zeros_(self.native[-1].weight);nn.init.zeros_(self.native[-1].bias)

    def operator(self,x,f):
        mean=x.mean(2,keepdim=True);center=x-mean
        variance=F.avg_pool2d(center.square().mean(2),5,1,2,count_include_pad=False)
        sd=(variance+.02*variance.mean((-1,-2),keepdim=True)+1e-7).sqrt()[:,:,None]
        d=x.diff(dim=2);last=x[:,:,-1:];n=len(x);t=f.size(2)
        feats=[mean[:,:,0]/.1,(last-mean)[:,:,0]/sd[:,:,0],(sd[:,:,0]/.02).log(),(x[:,:,-1]-x[:,:,0])/sd[:,:,0]]
        for q in (d[:,:,-1:],d[:,:,-3:],d,center[:,:,-4:],center):
            feats.append(q.mean(2)/sd[:,:,0])
        feats.append((d.square().mean(2)+1e-12).sqrt()/sd[:,:,0])
        ctx=self.enc(pool(torch.cat([v.asinh() for v in feats],1)))
        prior=as_tile(self.prior(ctx).float())
        fc=(f-mean)/sd;fl=(f-last)/sd;change=torch.cat([fl[:,:,:1],f.diff(dim=2)/sd],2)
        def across(z):return z[:,None].expand(-1,t,-1,-1,-1)
        # Adjacent forecast differences and gradients use forecast values, never target values.
        spatial=(torch.roll(fc,1,-1)-torch.roll(fc,-1,-1))*.5
        idx=torch.arange(1,t+1,device=x.device,dtype=x.dtype)/20
        lead=idx[None,None,:,None,None].expand(n,1,-1,*f.shape[-2:])
        local=pool(torch.cat([fc.asinh(),fl.asinh(),change.asinh(),spatial.asinh(),lead,lead.square()],1)).transpose(1,2)
        ctx_t=across(ctx);out=self.op(torch.cat((ctx_t,local),2).flatten(0,1)).float().reshape(n,t,2,8,*ctx.shape[-2:])
        v=up(out.permute(0,2,1,3,4,5));res=v[:,:,:,0]+v[:,:,:,1]*fc.asinh();amps=v[:,:,:,2:5];hid=v[:,:,:,5:8]
        return dict(f=f,s=sd,base=f+sd*res,amps=amps,hid=hid,prior=prior,ctx=ctx_t,feat=local)
    @staticmethod
    def predict_gate(st,z):
        gate=(st['hid']+lift(z)).tanh()-st['hid'].tanh()
        return st['base']+st['s']*(st['amps']*gate).sum(3)
    def fit_gate(self,support,targets,query):
        vec=[];errors=[];innerloss=[]
        for st,y in zip(support,targets):
            p=self.predict_gate(st,st['prior']);innerloss.append((p-y).square().mean())
            e=(y-p)/st['s'];h=st['hid']+lift(st['prior']);phi=st['amps']*(1-h.tanh().square())
            if self.arm=='square':e=e.square().clamp_min(1e-14).sqrt()
            if self.arm=='mispair':e=e.flip(2).roll((7,11),(-2,-1))
            vec.append(blocks(phi));errors.append(blocks(e.unsqueeze(3)))
        v=torch.cat(vec,-2);e=torch.cat(errors,-2)
        gram=(v.transpose(-1,-2)@v)/v.size(-2);rhs=(v.transpose(-1,-2)@e).squeeze(-1)/v.size(-2)
        diag=gram.diagonal(dim1=-2,dim2=-1);power=diag.mean(-1,keepdim=True)+.0005
        # Parameter updates operate at each 8x8 tile across both physical components and all observed targets.
        if self.arm=='no_update':
            features=as_tile(query['ctx'][:,0,:12].float());dz=self.inner(features)
        else:
            features=torch.cat(((rhs/power.sqrt()).asinh(),(diag/power).asinh(),(gram[...,0,:]/power).asinh(),query['prior'].tanh()),-1)
            learned=self.inner(features)
            if self.arm=='regression':dz=learned+rhs/(power+.01)
            elif self.arm=='error_weight':
                dz=torch.zeros_like(rhs)+learned
            else:
                damp=(.05+F.softplus(learned))*power+.001
                dz=torch.linalg.solve(gram+torch.diag_embed(damp),rhs[...,None]).squeeze(-1)
        eff=(2.*self.step.tanh())*dz.tanh()
        return eff,sum(innerloss)/len(innerloss),rhs,diag

    def forward(self,x,b,ff8,ff12,ff20,details=False):
        support=[self.operator(x[:,:,:cut],f) for cut,f in zip((8,12),(ff8,ff12))]
        query=self.operator(x,ff20);ys=(x[:,:,8:],x[:,:,12:]);eff,inner,rhs,diag=self.fit_gate(support,ys,query)
        raw=self.predict_gate(query,query['prior']);hist=self.predict_gate(query,query['prior']+eff)
        if self.arm=='error_weight':hist=raw
        if self.arm=='history':b=ff20
        delta=(b-ff20)/query['s'];n,t=len(x),b.size(2);risk=rhs.abs().mean(-1)[...,None];risk=lift(risk)[:,0,0]
        risk=pool(risk)[:,None].expand(-1,t,-1,-1,-1)
        if self.arm=='no_update':risk=risk*0
        cue=torch.cat([pool(delta.asinh()).transpose(1,2),pool(delta.abs().asinh()).transpose(1,2),
                       pool(((hist-ff20)/query['s']).asinh()).transpose(1,2),risk,query['feat'][:,:,:1]],2)
        gate=up(self.native(torch.cat([query['ctx'],cue],2).flatten(0,1)).float().reshape(n,t,2,*query['ctx'].shape[-2:]).transpose(1,2))
        p=hist+gate.tanh()*(b-ff20)
        return (p,inner,hist,raw,eff,gate,rhs,diag) if details else p
