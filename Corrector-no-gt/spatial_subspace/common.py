from pathlib import Path
import torch
from torch import nn
from analog import Templates,features
from correct import stage
from flow import Native,ROOT,cases,fields
from neural import Head,descriptors

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
WEIGHTS=HERE/'weights'
SCALE=.012


class Background:
    def __init__(self):
        self.templates=Templates()
        self.w=torch.load(ROOT/'models/analogsplit_s20_seed42_r1.pt',map_location='cuda')
        self.diag=torch.load(ROOT/'models/analogdiagonal_s20_seed42_r1.pt',map_location='cuda')

    def memory(self,x,exclude=None):
        return self.templates.context(x,exclude)[3]

    def correction(self,x,h,b,t,mu,diagonal=False):
        arm='analogdiagonal' if diagonal else 'analogsplit'
        feats=features(arm,(None,None,None,mu),x,h,b,None)
        w=self.diag if diagonal else self.w
        return torch.einsum('bctyxk,ck->bctyx',feats,w[stage(t)])


class HeadWithBackground(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=Head('nnfree',20).net
        self.net[0]=nn.Conv2d(34,40,3,padding=1)

    def forward(self,x,h,b,t,mu,base_c):
        desc,speed=descriptors(x,h,b,t)
        extra=(mu[:,:,0]-x.mean(2))/speed
        delta=self.net(torch.cat((desc,extra),1)).reshape_as(b)*speed[:,None]*.1
        return base_c+delta


def load_head(arm,seed=42):
    model=HeadWithBackground().cuda().eval()
    model.load_state_dict(torch.load(WEIGHTS/f'{arm}_{seed}.pt',map_location='cuda'))
    return model


def batches(split,starts,horizon,size=6):
    rows=cases(split,starts,horizon)
    for i in range(0,len(rows),size):
        batch=rows[i:i+size]
        yield batch,fields(batch,0,20)


def issue(native,bg,x,mu,horizon,policy):
    h=x
    for t in range(0,horizon,20):
        b=native(h)
        base_c=bg.correction(x,h,b,t,mu)
        c=policy(x,h,b,t,mu,base_c)
        yield t,h,b,base_c,c
        h=(b+c).contiguous()
