"""Matched source-only training. B always uses the arm's own issued residuals. A ends on its own rollouts."""
import sys
import time
import numpy as np
import pandas as pd
import torch
from .register import HERE,RESULT,SEEDS,read,save,sha
from .base import Bases
from .stream import Stream
from .head import FieldHead, ARMS, UNIT
from .measure import dataset,replay,save_tables
from .tape import tape,Refreshed

def checkpoint(protocol,arm,seed):
    return RESULT/'checkpoints'/f'{protocol}-{arm}-{seed}.pt'

def load_head(protocol,arm,seed):
    m=FieldHead(protocol[:1],arm,seed).cuda()
    m.load_state_dict(torch.load(checkpoint(protocol,arm,seed),map_location='cuda'))
    return m.eval().requires_grad_(False)

def fit(base, protocol, method, data, fields, arm, seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=FieldHead(protocol[:1],arm,seed).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    records=[]
    # A starts from incumbent fields, then trains on full independent candidate paths.
    # B can reuse the frozen reference at every update, as the input is identically refreshed.
    for epoch in range(14):
        live=protocol=='A' and epoch>=12
        t=time.monotonic();total=0.
        if epoch==12:
            for group in opt.param_groups:group['lr']=.0007
        for ix in np.array_split(rng.permutation(len(data)),(len(data)+4)//5):
            uv=data[ix].cuda()
            frozen=fields[ix].cuda()
            source=base if live else Refreshed(uv,frozen)
            x=uv[:,:,:20]
            stream=Stream(source,method,protocol[:1],x,net)
            loss=0.
            for j in range(9):
                y=uv[:,:,20*j+20:20*j+40]
                if protocol=='A' and not live:
                    # Supervised initialization on the unmodified baseline path.
                    h=x if not j else frozen[:,j-1]
                    prev=x if j==1 else frozen[:,j-2] if j>1 else None
                    d,z=net(h,frozen[:,j],j,None,None if not j else h,prev,stream.state)
                    stream.state=tuple(q.detach() for q in z)
                    p=frozen[:,j]+d
                else:
                    p=stream.issue()
                    if protocol.startswith('B'):stream.reveal(y)
                local=((y-p)/UNIT).square().mean()/9
                local.backward()
                loss+=float(local.detach())
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step();opt.zero_grad(set_to_none=True)
            total+=len(ix)*loss
        records.append(dict(epoch=epoch+1,loss=total/len(data),seconds=time.monotonic()-t,
                            policy='own' if protocol.startswith('B') or live else 'incumbent-init'))
    path=checkpoint(protocol,arm,seed);path.parent.mkdir(exist_ok=True)
    torch.save(net.state_dict(),path)
    pd.DataFrame(records).to_csv(path.with_suffix('.csv'),index=False)
    return net.eval().requires_grad_(False)

@torch.no_grad()
def score(provider,protocol,method,data,rows,arm,seed,net,role):
    name=f'{protocol}-{arm}-{seed}'
    bucket,elapsed=replay(provider,method,protocol[:1],data,rows,net)
    folder=RESULT/role
    save_tables(bucket,folder,name)
    save(folder/(name+'-cost.json'),dict(seconds=elapsed,forecasts=9*len(rows),
         source_reference=method,weights=sha(checkpoint(protocol,arm,seed).read_bytes())))

def run(protocol,seeds):
    base=Bases();method=read(RESULT/'reference.json')[protocol]
    data,rows=dataset('fit')
    val,vr=dataset('selection')
    fields=tape(base,'fit',protocol,method,data,rows)
    src=base if protocol=='A' else Refreshed(val,tape(base,'selection',protocol,method,val,vr))
    for seed in seeds:
        for arm in ARMS[protocol[:1]]:
            target=RESULT/'selection'/f'{protocol}-{arm}-{seed}-cost.json'
            if target.exists():continue
            t=time.monotonic()
            path=checkpoint(protocol,arm,seed)
            net=load_head(protocol,arm,seed) if path.exists() else fit(base,protocol,method,data,fields,arm,seed)
            score(src,protocol,method,val,vr,arm,seed,net,'selection')
            print(protocol,arm,seed,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':run(sys.argv[1],list(map(int,sys.argv[2:])) or SEEDS)
