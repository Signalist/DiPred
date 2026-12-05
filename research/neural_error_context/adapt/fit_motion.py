import csv,time,json
import numpy as np
import torch
from fit_state import device,load_split,probability
from motion import Motion,ROOT
def main():
    device();torch.manual_seed(42);rng=np.random.default_rng(42)
    tr=load_split('fit');x=tr['x'].cuda();rows=tr['rows'];del tr
    va=load_split('source_selection');v=va['x'].cuda();vw=torch.tensor(probability(va['rows']),device='cuda',dtype=torch.float);del va
    m=Motion().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.001);steps=1600;best=1e3
    def calc(x,ix,t):
        a,b,c=[x[ix,:,t-k] for k in (2,1,0)]
        y=torch.stack([x[ix,:,t+k] for k in (1,2,4)],2)
        return (m(a,b,c)-y).square().mean((1,3,4))
    start=time.perf_counter()
    with (ROOT/'motion.csv').open('w') as f:
        log=csv.writer(f);log.writerow(['step','train','grad','val1','val2','val4','s'])
        for j in range(steps+1):
            val=[None]*3
            if j%100==0:
                with torch.no_grad():
                    vals=[torch.cat([calc(v,ix,torch.full_like(ix,t)) for ix in torch.arange(len(v),device='cuda').split(12)]) for t in (5,9,14)]
                    val=(vw@torch.stack(vals).mean(0)).tolist()
                if np.mean(val)<best:
                    best=np.mean(val);torch.save(dict(weights=m.state_dict(),seed=42,step=j,val=val,budget=steps),ROOT/'motion.pt')
            if j==steps:log.writerow([j,None,None,*val,time.perf_counter()-start]);break
            ix=torch.tensor(rng.choice(len(x),16,p=probability(rows)),device='cuda');t=torch.randint(2,16,(16,),device='cuda')
            l=calc(x,ix,t);loss=l.mean()/.02**2
            opt.zero_grad(set_to_none=True);loss.backward();g=torch.nn.utils.clip_grad_norm_(m.parameters(),3);opt.step()
            log.writerow([j,float(l.mean()),float(g),*val,time.perf_counter()-start])
    print('motion best',best,'s',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
