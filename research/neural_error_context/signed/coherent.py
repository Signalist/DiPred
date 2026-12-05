"""Signed transfer of observed errors for the same trainable short-prefix forecaster."""
from paths import HERE
from proxy import restore_proxy
from operator_net import nn,F,torch,scale

class CoherentOperator(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm;self.proxy=restore_proxy();rank=8
        self.value=nn.Sequential(nn.Conv2d(18,rank,3,padding=1,bias=False),nn.Tanh())
        self.context=nn.Sequential(nn.Conv2d(164+rank,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU())
        self.out=nn.Conv2d(32,40*(3+rank),1);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    @torch.no_grad()
    def observed(self,x,m,s):
        cuts=[8,11,14,20];leads=torch.as_tensor([0,2,5],device=x.device)
        crops=torch.cat([x[:,:,c-8:c] for c in cuts]);pred=self.proxy(crops).reshape(4,len(x),2,20,*x.shape[-2:]);v=pred[3];e=[];other=[]
        for i,c in enumerate(cuts[:3]):
            target=x.index_select(2,c+leads);f=pred[i].index_select(2,leads);e.append((target-f)/s);other.append((target-x[:,:,c-1:c])/s)
        vals=torch.stack(e,1);raw=torch.stack(other,1)
        return v,vals,raw
    def forward(self,x,q,h,parts=False):
        m,s=scale(x);v,e,raw=self.observed(x,m,s)
        if self.arm=='proxy_xonly':q=h
        if self.arm in ('proxy_raw','proxy_direct'):e=raw
        elif self.arm=='proxy_square':e=e.square()
        elif self.arm=='proxy_mispair':e=e.flip((1,3)).roll((7,11),(-2,-1))
        state=self.value(e.flatten(1,3).asinh())
        base=torch.cat([((a-m)/s).flatten(1,2).asinh() for a in (x,q,h,v)]+[(m[:,:,0]/.1).asinh(),(s[:,:,0]/.02).log().clamp(-12,8)],1)
        logits=self.out(self.context(torch.cat([base,state],1))).float().reshape(len(x),2,20,11,*x.shape[-2:]);mix=logits[:,:,:,0:3].softmax(3)
        # The learned directional source maps are fields with both physical components
        # and spatial neighborhoods. Emitted fields can leave all historical and q spans.
        coeff=logits[:,:,:,3:];d=(coeff*state[:,None,None]).sum(3)*s/(8**.5)
        if self.arm=='proxy_direct':d=coeff.sum(3)*s/(8**.5)
        if self.arm=='proxy_blend':d=d*0
        center=mix[:,:,:,0]*h+mix[:,:,:,1]*q+mix[:,:,:,2]*v
        return (center+d,center,d,mix[:,:,:,1],state) if parts else center+d
