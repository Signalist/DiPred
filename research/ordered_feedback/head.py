"""Small spatial field state. Every readout receives the same observed history and frozen reference."""
import hashlib
import numpy as np
import torch
from torch import nn

WIDTH=12
UNIT=.02
ARMS={'A':['ordered','direct'], 'B':['ordered','direct','mean','shuffle','raw_pair','mask','phase','spatial']}

def scramble(field, anchor, j, seed):
    # One joint temporal permutation across all sites and both channels, varying by trajectory/window.
    keys=anchor[:,0,0,:2,:2].detach().cpu().contiguous().numpy()
    idx=[]
    for key in keys:
        digest=hashlib.sha256(key.tobytes()+f'{j}/{seed}'.encode()).digest()
        idx.append(np.random.default_rng(int.from_bytes(digest[:8],'little')).permutation(20))
    order=torch.as_tensor(np.stack(idx),device=field.device)[:,None,:,None,None].expand_as(field)
    return field.gather(2,order)

def displace(field, anchor, j, seed, arm):
    keys=anchor[:,0,0,:2,:2].detach().cpu().contiguous().numpy()
    shifted=[]
    for v,key in zip(field,keys):
        digest=hashlib.sha256(key.tobytes()+f'{j}/{seed}/{arm}'.encode()).digest()
        rng=np.random.default_rng(int.from_bytes(digest[:8],'little'))
        if arm=='phase':
            shifted.append(v.roll(int(rng.integers(1,20)),1))
        else:
            shifts=(int(rng.integers(1,32)),int(rng.integers(1,64)))
            shifted.append(v.roll(shifts,(-2,-1)))
    return torch.stack(shifted)

class FieldHead(nn.Module):
    def __init__(self,protocol,arm,seed):
        super().__init__()
        if arm not in ARMS[protocol]:raise ValueError((protocol,arm))
        self.protocol,self.arm,self.seed=protocol,arm,seed
        self.encode=nn.Sequential(nn.Conv2d(124,WIDTH,1),nn.SiLU(),
                                  nn.Conv2d(WIDTH,WIDTH,3,padding=1),nn.SiLU())
        self.transport=nn.Conv2d(WIDTH,WIDTH,3,padding=1,bias=False)
        self.gate=nn.Parameter(torch.zeros(9,WIDTH))
        self.output=nn.Conv2d(WIDTH,40,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,h,base,j,feedback,issued,prev_history,state):
        last=h[:,:,-1:]
        flags=h.new_zeros((len(h),2,*h.shape[-2:]))
        if issued is None:
            field=torch.zeros_like(h)
        elif self.protocol=='A':
            flags[:,0]=1
            field=issued-prev_history
        else:
            if feedback is None:raise RuntimeError('Missing matured feedback')
            flags[:,1]=1
            field=feedback
            if self.arm=='mean':field=field.mean(2,keepdim=True).expand_as(h)
            if self.arm=='shuffle':field=scramble(field,h,j,self.seed)
            if self.arm in ('phase','spatial'):field=displace(field,h,j,self.seed,self.arm)
            if self.arm=='raw_pair':field=issued-last
            if self.arm=='mask':field=h-last
        features=[((v-last)/UNIT).flatten(1,2) for v in (h,base)]
        features.extend([last.squeeze(2),field.flatten(1,2)/UNIT,flags])
        e=self.encode(torch.cat(features,1))
        if self.arm=='direct':
            # All past local encodings are read in parallel, with learned lag-specific coefficients.
            bank=() if state is None else state
            if bank:
                weights=self.gate[:len(bank)].sigmoid().flip(0)
                summed=(torch.stack(bank)*weights[:,None,:,None,None]).sum(0)/len(bank)
                z=e+self.transport(summed).tanh()
            else:z=e
            memory=bank+(e,)
        else:
            z=e if state is None else e+self.gate[j].sigmoid()[None,:,None,None]*self.transport(state[0]).tanh()
            memory=(z,)
        return UNIT*self.output(z).reshape_as(h),memory
