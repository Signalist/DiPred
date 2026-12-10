"""Replay an actual source issue with and without cached predictions before external evaluation."""
import time
import pandas as pd
import torch
from issue_reverse import ReverseIssue
from issue_spatial import SpatialIssue
from issued import HERE, bundle
from fit_state import device

def measure(run, repeat):
    values=[]
    for _ in range(repeat):
        torch.cuda.synchronize()
        start=time.perf_counter()
        pred=run()
        torch.cuda.synchronize()
        values.append(1000*(time.perf_counter()-start))
    return pred, sorted(values)[len(values)//2]

def main():
    device()
    x,bank,_=bundle('source_selection')['data']
    x=x[:1].cuda().contiguous()
    bank=bank[:1].cuda().contiguous()
    rows=[]
    for family,cls in [('direction',ReverseIssue),('spatial',SpatialIssue)]:
        for arm in ('signed','history'):
            model=cls(arm=arm)
            cached,t0=measure(lambda:model.from_fields(x,bank),5)
            native,t1=measure(lambda:model(x),5)
            err=(cached-native).abs().max().item()
            if not torch.allclose(cached,native,rtol=2e-3,atol=2e-5):
                raise RuntimeError((family,arm,err))
            n=sum(p.numel() for p in model.n.parameters())
            observer=sum(p.numel() for p in model.observer.parameters())
            rows.append(dict(family=family,arm=arm,batch=1,repeats=5,hardware=torch.cuda.get_device_name(),native_issues=int(arm!='history'),denoises=4*int(arm!='history'),head_parameters=n,reverse_parameters=observer,cached_head_ms=t0,complete_issue_ms=t1,max_output_error=err))
    pd.DataFrame(rows).to_csv(HERE/'issue_cost.csv',index=False)

if __name__=='__main__':main()
