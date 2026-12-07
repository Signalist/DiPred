"""Source-only causal training probe after the measured half-pulse propagation reversal."""
import copy
import time
import numpy as np
import pandas as pd
import torch
from research.simpleres_regression.model import delta
from .base import Bases
from .head import FieldHead,UNIT
from .register import HERE,RESULT,read,save,sha
from .measure import dataset,replay,save_tables
from .stream import Stream
from .train import checkpoint

def tail(base,h):
    n=base.e.native
    raw=n.predictor.sample((h-n.mean)/n.std)*n.std+n.mean
    m,k,mu,sd=base.e.spec
    return raw+delta(m,k,h,raw,mu,sd)

def main():
    base=Bases()
    method=read(RESULT/'reference.json')['A']
    data,_=dataset('fit')
    val,rows=dataset('selection')
    groups=np.array_split(np.arange(len(data))[::4],3)
    x=val[:2,:,:20].cuda().contiguous().requires_grad_(True)
    t=tail(base,x);given=base.e.local(x.detach())[1]
    torch.testing.assert_close(t,given,rtol=1e-6,atol=1e-7)
    grad=float(torch.autograd.grad(t.square().mean(),x)[0].norm())
    assert grad>0 and all(not p.requires_grad for p in base.e.native.parameters())
    out=RESULT/'pulse-training';out.mkdir(exist_ok=True)
    scores={}
    for arm in ('truncated','through_tail'):
        tick=time.monotonic()
        net=FieldHead('A','ordered',42).cuda()
        net.load_state_dict(torch.load(checkpoint('A','ordered',42)))
        opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.001)
        for ix in groups:
            uv=data[ix].cuda()
            s=Stream(base,method,'A',uv[:,:,:20],net)
            for j in range(9):
                p=s.issue();y=uv[:,:,20*(j+1):20*(j+2)]
                loss=((p-y)/UNIT).square().mean()
                if j<8:
                    # Identical forward prediction and losses in both arms. Only the
                    # derivative of the common successor w.r.t. this publication changes.
                    after=tail(base,p if arm=='through_tail' else p.detach())
                    loss=loss+((after-uv[:,:,20*(j+2):20*(j+3)])/UNIT).square().mean()
                (loss/9).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step();opt.zero_grad(set_to_none=True)
        torch.save(net.state_dict(),out/(arm+'.pt'))
        with torch.no_grad():bucket,evaltime=replay(base,method,'A',val,rows,net.eval())
        save_tables(bucket,out,arm)
        scores[arm]=dict(mse=pd.concat(bucket['blocks']).groupby('file').mse.mean().mean(),
                         weight_sha=sha((out/(arm+'.pt')).read_bytes()),elapsed=time.monotonic()-tick,evaluation=evaltime)
    ref=pd.read_csv(RESULT/'selection'/('A-'+method+'-blocks.csv.gz')).groupby('file').mse.mean().mean()
    save(out/'decision.json',dict(results=scores,reference=ref,initial=sha(checkpoint('A','ordered',42).read_bytes()),
        tail_forward_diff=float((t-given).abs().max()),tail_input_gradient=grad,
        gate=bool(scores['through_tail']['mse']<.97*ref and scores['through_tail']['mse']<scores['truncated']['mse'])))
if __name__=='__main__':main()
