"""Deployment from one [batch,2,20,32,64] observed tensor, with an invariant physical clock."""
import argparse
from .core import *
from .score import TRAINED

class Forecast(nn.Module):
    def __init__(self,method=None,seed=42):
        super().__init__()
        lock=json.loads((OUT/'study-lock.json').read_text())
        choice=json.loads((OUT/'recommendation.json').read_text())
        assert choice['study_sha']==digest(OUT/'study-lock.json')
        self.method=k=method or choice['selected']
        if seed not in SEEDS:raise ValueError('Unknown released seed')
        if k not in (*TRAINED,'native','simple','mean318','detach318','archived_direct','corr'):raise ValueError(k)
        self.native=Native()
        if k in ('corr','corr_refit'):
            if k=='corr' and seed!=42:raise ValueError('Historical CORR has one released seed, 42')
            self.corr=load_net('nnfree',20,42) if k=='corr' else load_net_fit(k,seed)
        elif k!='native':
            self.base,self.base_kind,mu,sd=base_model(seed)
            self.register_buffer('mu',mu);self.register_buffer('sd',sd)
            if k not in ('simple','archived_direct'):
                self.mean=load_trajectory('trajectory_direct_detach' if k=='detach318' else 'trajectory_direct',seed)
            if k=='archived_direct' or k.startswith('strong_'):self.archive=load_head('direct',seed,'common')[0]
            if k in TRAINED:self.net=load_net_fit(k,seed)
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self,history,horizon=200):
        if history.ndim!=5 or history.shape[1:]!=(2,20,32,64) or horizon<=0 or horizon%20:
            raise ValueError('Require one observed 20-frame prefix and a positive whole-block horizon')
        x=history.to(device=self.native.mean.device,dtype=self.native.mean.dtype).contiguous();h=x;out=[]
        for j in range(horizon//20):
            b=self.native(h.contiguous());k=self.method
            if k=='native':p=b
            elif k in ('corr','corr_refit'):p=b+self.corr(x,h,b,j*20)
            else:
                f=b+delta(self.base,self.base_kind,h,b,self.mu,self.sd)
                age=h.new_full((len(h),),min(j/9,1.))
                if k=='simple':p=f
                elif k=='archived_direct':p=f+self.archive(x,h,b,f,age,self.mu,self.sd)[0]
                else:
                    m=self.mean(x,h,b,f,age,self.mu,self.sd)[0]
                    if k in ('mean318','detach318'):p=f+m
                    elif k.startswith('strong_'):
                        a=self.archive(x,h,b,f,age,self.mu,self.sd)[0]
                        p=f+a+self.net(x,h,b,f,m,age,self.mu,self.sd,a)
                    else:p=f+m+self.net(x,h,b,f,m,age,self.mu,self.sd)
            out.append(p);h=p
        return torch.cat(out,2)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('observed');p.add_argument('output');p.add_argument('--horizon',type=int,default=200)
    p.add_argument('--method');p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    x=torch.load(a.observed,map_location='cpu')
    torch.save(Forecast(a.method,a.seed)(x,a.horizon).cpu(),a.output)
