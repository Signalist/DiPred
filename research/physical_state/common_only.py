"""Post-hoc isolation of the four shared anomaly features versus simple temporal-amplitude scaling."""
import json
import torch
from .data import Bases,OUT,ROLES,read_cases,common_tape,common_windows
from .delay import center
from .model import Moments,UNIT
from .score import Scores
from .stream import Forecast

ARMS=('shared','amplitude')


def features(arm,h,r,b,p):
    if arm=='amplitude':
        return center(p)[...,None]/UNIT
    return torch.stack([center((v/UNIT).tanh()) for v in (center(h),center(r),center(b),center(p-b))],-1)


def apply(arm,h,r,b,p,w):
    delta=(features(arm,h,r,b,p)*w[None,:,None,None,None]).sum(-1)
    rms=delta.square().mean(2,keepdim=True).sqrt().clamp_min(1e-10)
    cap=.45*center(p).square().mean(2,keepdim=True).sqrt().clamp_min(.005)
    return p+delta*(cap/rms).clamp(max=1)


def fit(uv,tape,proto):
    weights={}
    for arm in ARMS:
        moments=[Moments(),Moments()]
        for i,j,h,r,b,p,y in common_windows(uv,tape,proto):
            z=features(arm,h,r,b,p)[:,:,:,j%2::2,(i+j)%2::2]
            e=center(y-p)[:,:,:,j%2::2,(i+j)%2::2]
            for c,m in enumerate(moments):
                m.add(z[:,c].reshape(-1,z.shape[-1]),e[:,c].reshape(-1,1))
        weights[arm]=torch.stack([m.solve()[:,0] for m in moments])
    return weights


class SharedForecast(Forecast):
    def __init__(self,observed,protocol,arm='shared',base=None,weight=None):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(observed,protocol,'reference',base)
        self.direction=arm
        if weight is None:
            model=json.loads((OUT/f'common-only-weights-{protocol}.json').read_text())
            weight=torch.tensor(model[arm],device=self.h.device)
        self.weight=weight

    def issue(self):
        h,r=self.h,self.r
        reference=super().issue()
        p=apply(self.direction,h,r,self.native,reference,self.weight)
        if self.protocol=='A':
            self.h=p.detach().clone()
            self.r=self.h-self.native
        return p


@torch.no_grad()
def main():
    base=Bases()
    train,rows=read_cases('fit')
    for proto in ('A','B'):
        ws=fit(train,common_tape(base,'fit',proto,train,rows),proto)
        (OUT/f'common-only-weights-{proto}.json').write_text(json.dumps({k:v.tolist() for k,v in ws.items()})+'\n')
        for role in ROLES:
            uv,meta=read_cases(role)
            scores=Scores(meta)
            for i in range(0,len(uv),5):
                seq=uv[i:i+5].cuda()
                for arm,w in ws.items():
                    stream=SharedForecast(seq[:,:,:20],proto,arm,base,w)
                    for j in range(9):
                        p=stream.issue()
                        y=seq[:,:,20*j+20:20*j+40]
                        scores.add(i,j,arm,p,y,seq[:,:,:20])
                        if proto=='B':
                            stream.reveal(y)
            scores.save(f'common-{role}-{proto}')
            print('common',role,proto,flush=True)

if __name__=='__main__':
    main()
