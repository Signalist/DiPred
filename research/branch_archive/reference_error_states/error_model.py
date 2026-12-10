import math
import torch
from torch import nn
from torch.nn import functional as F
from common import ROOT,UNIT

class Encoder(nn.Sequential):
    def __init__(self,channels):
        super().__init__(nn.Conv2d(channels,32,1),nn.SiLU(),
                         nn.Conv2d(32,32,3,padding=1,padding_mode='replicate'),nn.SiLU())

class FirstEntry(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=Encoder(122)
        self.head=nn.Conv2d(32,42,1)
    def forward(self,z):
        return self.head(self.encoder(z)).reshape(len(z),2,21,32,64)

class Residual(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.encoder=Encoder(122)
        self.head=nn.Conv2d(32,240,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self,z,tau):
        fields=self.head(self.encoder(z)).reshape(len(z),2,20,6,32,64)
        logits,values=fields.split(3,3)
        proba=logits.softmax(3)
        neg,neutral,pos=values.unbind(3)
        amps=tau.unsqueeze(3)*torch.stack((-(1+F.softplus(neg)),neutral.tanh(),1+F.softplus(pos)),3)
        if self.arm.startswith('mix'):
            d=(proba*amps).sum(3)
        else:
            # Unrestricted linear path and nonlinear readout channels. No predicted probability enters the MTL decoder.
            d=UNIT*(neutral+F.silu(neg)+F.silu(pos))/math.sqrt(1.5)
            if self.arm=='wide':
                d=(d+UNIT*F.silu(logits).sum(3))/math.sqrt(1.75)
        return d,logits,amps

class Readout(nn.Module):
    def __init__(self,full=False):
        super().__init__()
        self.encoder=Encoder(164 if full else 124)
        self.head=nn.Conv2d(32,40,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
    def forward(self,z):
        return UNIT*self.head(self.encoder(z)).reshape(len(z),2,20,32,64)

def representation(z,extra,arm):
    # Shared absolute mean, relative v and v-b. Exactly 42 channels available for each representation.
    full=arm.startswith("plus_")
    arm=arm[5:] if full else arm
    aux=z[:,2:42] if arm=="history" else extra
    return torch.cat([z if full else torch.cat([z[:,:2],z[:,42:]],1),F.pad(aux,(0,0,0,0,0,42-aux.size(1)))],1)
