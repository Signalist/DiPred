"""Change the reference and the modes that the original center may shrink independently."""
import json
import torch
import pandas as pd
from long_piv import backbone
from residual_evolution.propagate import stage
from .data import OUT,WEIGHTS,array,dataset
from .memory import WakeMemory,load_bank,flatten

@torch.no_grad()
def run(seed):
    k=torch.tensor(json.loads((WEIGHTS/f'center_{seed}.json').read_text())['ls1'],device='cuda')
    net=backbone.load('cylinder',seed);bank=load_bank();out=[]
    arms=['native','prefix','climate','prefix_protect','climate_protect']
    for role in ('fit','dev'):
        rows=dataset(role)
        for j in range(0,len(rows),8):
            r=rows[j:j+8];x=array(r,'x');y=array(r,'y');mem=WakeMemory(x,bank,[a['file'] for a in r])
            pref=x.mean(2,keepdim=True);hs={a:x for a in arms}
            for t in range(0,1200,20):
                vlist=net(torch.cat(list(hs.values()))).split(len(x))
                for a,b in zip(arms,vlist):
                    ref=pref if a.startswith('prefix') else mem.ref
                    diff=ref-b.mean(2,keepdim=True);fluct=b-b.mean(2,keepdim=True)
                    if a.endswith('protect'):
                        def proj(q):
                            f=flatten(q)/mem.speed[:,None,None]
                            z=(f[:,None]@mem.basis)/mem.sig[:,:,None]
                            return mem.combine(z)
                        diff=diff-proj(diff);fluct=fluct-proj(fluct)
                    cm,ca=k[stage(t)].unbind()
                    v=b if a=='native' else b+cm[None,:,None,None,None]*diff+ca[None,:,None,None,None]*fluct
                    e=v-y[:,:,t:t+20];avg=e.mean(2,keepdim=True)
                    mat=torch.stack([e.square().mean((1,2,3,4)),avg.square().mean((1,2,3,4)),(e-avg).square().mean((1,2,3,4))],1).cpu().numpy()
                    out.extend(dict(role=role,file=s['file'],start=s['start'],first=t+1,arm=a,mse=v0[0],mean_error=v0[1],fluct_error=v0[2]) for s,v0 in zip(r,mat))
                    hs[a]=v
    pd.DataFrame(out).to_csv(OUT/f'background_{seed}.csv.gz',index=False)

if __name__=='__main__':
    for s in (7,42,109):run(s)
