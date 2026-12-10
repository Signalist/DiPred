"""One learned predictor for both truncated observed support and the issue-time forecast."""
import argparse,json,hashlib
from paths import HERE
from operator_net import torch,nn,F,scale
from data_src import prepare
from fit_state import device,probability
import numpy as np,pandas as pd

class Proxy(nn.Module):
    def __init__(self):
        super().__init__();self.enc=nn.Sequential(nn.Conv2d(20,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU());self.out=nn.Conv2d(32,40,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,x):
        x=x[:,:,-8:];m,s=scale(x);zz=torch.cat([((x-m)/s).flatten(1,2).asinh(),(m[:,:,0]/.1).asinh(),(s[:,:,0]/.02).log().clamp(-12,8)],1)
        y=self.out(self.enc(zz)).float();return x[:,:,-1:]+s*y.reshape(len(x),2,20,*x.shape[-2:])

def restore_proxy():
    ck=torch.load(HERE/'source_proxy.pt',map_location='cpu');net=Proxy().cuda().eval().requires_grad_(False);net.load_state_dict(ck['weights']);return net

def run(steps):
    device();d=prepare('fit');va=prepare('source_selection');train={k:[col[i].cuda() for i in (0,2)] for k,col in d['views'].items()};tensors={k:[col[i].cuda() for i in (0,2)] for k,col in va['views'].items()}
    torch.manual_seed(4109);rng=np.random.default_rng(4109);net=Proxy().cuda().to(memory_format=torch.channels_last);opt=torch.optim.AdamW(net.parameters(),lr=.001);best=float('inf');rows=[]
    for t in range(steps+1):
        row={'update':t}
        if t%150==0 or t==steps:
            with torch.no_grad():
                risks=[]
                for k,(x,y) in tensors.items():
                    z=torch.cat([net(a) for a in x.split(6)]);loss=(z-y).square().flatten(1).mean(1);last=(x[:,:,-1:]-y).square().flatten(1).mean(1)
                    table=pd.DataFrame(va['rows']).assign(p=loss.cpu().numpy(),ref=last.cpu().numpy()).groupby(['re','file']).mean(numeric_only=True).groupby('re').mean();v=float((table.p/table.ref).mean());risks.append(v);row[k]=v
                score=float(np.array([.5,.25,.25])@np.log(risks));row['score']=score
                if score<best:
                    best=score;torch.save(dict(weights=net.state_dict(),step=t,score=risks,seed=4109,steps=steps),HERE/'source_proxy.pt')
                print(t,risks,flush=True)
        if t<steps:
            ids=rng.choice(len(d['rows']),8,p=probability(d['rows']));kind=rng.choice(list(train),p=(.5,.25,.25));x,y=[a[ids] for a in train[kind]]
            if t%3==1:
                cut=rng.choice([8,11,14]);y=x[:,:,cut:cut+6];x=x[:,:,:cut]
            else:cut=20
            var=(x-x.mean(2,keepdim=True)).square().mean((1,2,3,4))+4.e-6
            with torch.autocast('cuda',dtype=torch.bfloat16):out=net(x)[:,:,:y.size(2)]
            error=(out-y).square().flatten(1).mean(1);loss=(error/var).mean();opt.zero_grad(set_to_none=True);loss.backward();g=nn.utils.clip_grad_norm_(net.parameters(),3);opt.step();row.update(loss=float(loss),mse=float(error.mean()),grad=float(g),cut=int(cut),view=kind)
            if t==int(.67*steps):opt.param_groups[0]['lr']=.0003
        rows.append(row)
        if t%150==0:pd.DataFrame(rows).to_csv(HERE/'source_proxy_curve.csv',index=False)
    print('sha256',hashlib.sha256((HERE/'source_proxy.pt').read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--steps',type=int,default=1500);run(a.parse_args().steps)
