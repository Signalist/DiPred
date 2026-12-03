"""Prefix CPU/GPU algebra and an explicit raw-masking reference for it."""
import torch
from torch.nn import functional as F
from spatial_state import Increment,spatial

def measured_only(x):
    blank=torch.zeros_like(x)
    blank[...,:32]=x[...,:32]
    blank[...,64:96]=x[...,64:96]
    return blank

class PrefixIncrement(Increment):
    def forward(self,x):
        enc=self.encoder
        history=measured_only(x)
        a=F.silu(enc.input(x)+enc.lead[None,:,None,None])
        observed=F.silu(enc.input(history)+enc.lead[None,:,None,None])
        # At output t, terms with s>t come from inputs masked BEFORE input().
        temporal=(F.linear(a.transpose(1,4),enc.time.weight.tril(),enc.time.bias)
                  +F.linear(observed.transpose(1,4),enc.time.weight.triu(1))).transpose(1,4)
        f=F.silu(a+temporal+spatial(enc.local,a))
        initial=self.initial(torch.cat((f[:,0],enc(history).mean(1)),-1)).tanh()
        if self.arm=='fir':
            bank=torch.cat((initial[:,None].expand(-1,4,-1,-1,-1),f),1)
            taps=torch.cat([g[:,4-l:24-l] for l,g in enumerate(bank.chunk(4,-1),1)],-1)
            z=(f+spatial(self.transition,taps)).tanh()
        else:
            assert self.arm=='k1'
            seq=[initial]
            for ft in f.unbind(1):
                seq.append((ft+self.transition(seq[-1].permute(0,3,1,2)).permute(0,2,3,1)).tanh())
            z=torch.stack(seq[1:],1)
        return self.output(torch.cat((f,z),-1)),z,f

def check(x):
    for arm in ('fir','k1'):
        m=PrefixIncrement(arm).cuda()
        _,z,f=m(x)
        for t in (0,7,18):
            masked=x.clone()
            masked[:,t+1:]=measured_only(x[:,t+1:])
            torch.testing.assert_close(f[:,t],m.encoder(masked)[:,t],rtol=2e-5,atol=3e-6)
            torch.testing.assert_close(z[:,t],m(masked)[1][:,t],rtol=2e-5,atol=3e-6)
