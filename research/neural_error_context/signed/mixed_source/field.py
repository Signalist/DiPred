"""Local neural physical fields conditioned on matching signed cutoff errors and strong experts."""
from io_mixed import torch
from operator_net import support,scale
from torch import nn

class MixedField(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm;rank=12;w=40
        self.key=nn.Sequential(nn.Conv2d(7,rank,1),nn.SiLU(),nn.Conv2d(rank,rank,1))
        self.value=nn.Sequential(nn.Conv2d(13,rank,3,padding=1),nn.SiLU(),nn.Conv2d(rank,rank,1))
        self.query=nn.Conv2d(204,rank,1)
        self.encoder=nn.Sequential(nn.Conv2d(204+rank,w,3,padding=1),nn.SiLU(),nn.Conv2d(w,w,3,padding=1),nn.SiLU(),nn.Conv2d(w,w,3,padding=1),nn.SiLU())
        self.out=nn.Conv2d(w,200,1);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,x,q,h,e,spec,details=False):
        if self.arm=='xonly':q=spec
        m,s=scale(x);allf=[((v-m)/s).asinh().flatten(1,2) for v in (x,q,h,e,spec)]
        f=torch.cat(allf+[(m[:,:,0]/.1).asinh(),(s[:,:,0]/.02).log().clamp(-12,8)],1)
        k,v=support(x,m,s,'raw' if self.arm=='raw' else self.arm);nt=k.size(1)
        keys=self.key(k.flatten(0,1)).unflatten(0,(len(x),nt));values=self.value(torch.cat([k,v],2).flatten(0,1)).unflatten(0,(len(x),nt));query=self.query(f)
        if self.arm in ('generic','plain_q','plain_s'):
            # Same full signed observations without example-specific key-query weights.
            state=(values+keys+query[:,None]).mean(1)
        else:
            weights=((keys*query[:,None]).sum(2)/keys.size(2)**.5).softmax(1);state=(values*weights[:,:,None]).sum(1)
        p=self.out(self.encoder(torch.cat((f,state),1))).float().reshape(len(x),2,20,5,*x.shape[-2:]);logits=p[:,:,:,1:]+p.new_tensor([0.,0.,0.,2.])[None,None,None,:,None,None];g=logits.softmax(3)
        field=p[:,:,:,0]*s
        if self.arm=='blend':field=field*0
        center=sum(g[:,:,:,j]*a for j,a in enumerate((q,h,e,spec)))
        if self.arm in ('plain_q','plain_s'):
            center=q if self.arm=='plain_q' else spec
            field=p.sum(3)*s/(5**.5)
            g=torch.zeros_like(g);g[:,:,:,0 if self.arm=='plain_q' else 3]=1
        if self.arm=='orthogonal':
            # One spatial coefficient per component/lead; the independently learned mixture remains local.
            with torch.autocast('cuda',enabled=False):
                basis=torch.stack((q-spec,h-spec,e-spec),3).flatten(-2).double()
                gram=basis@basis.transpose(-1,-2)
                kernel=torch.linalg.pinv(gram,rtol=1e-7,hermitian=True)
                coeff=kernel@(basis@field.flatten(-2).double()[...,None])
                field=field-(basis.transpose(-1,-2)@coeff).reshape_as(field).float()
        y=center+field
        return (y,center,field,g,state) if details else y
