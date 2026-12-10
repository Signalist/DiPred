"""Actual one-trajectory backbone count and legality of the independently retrained history issue."""
import json
import time
import numpy as np
import pandas as pd
import torch
from local_data import HERE, device
from issued import bundle,stream
from issue_phase import PhaseIssue
from time_clock import resample_time
from phase_net import move
from clock_controls import ClockControl


@torch.inference_mode()
def main():
    device()
    ds=bundle('source_selection')
    inp,meta=next(iter(stream('source_selection')))
    x,b,v=[inp[k][:1].cuda().contiguous() for k in ('x','b','v')]
    bank=ds['data'][1][:1].cuda()
    target=ds['data'][2][:1].cuda()
    methods={a:PhaseIssue(a) for a in ('time','direct','warp','time_history')}
    checks={};rawcost=[]
    for arm,model in methods.items():
        out=model.from_library(x,bank)
        common=model.from_fields(x,b,v)
        live=model(x)
        expected=0 if arm=='time_history' else 1
        assert (model.native is not None)==bool(expected)
        if model.native is not None:
            calls=[]
            hook=model.native.native.net.net.register_forward_pre_hook(lambda m,i:calls.append(int(i[1][0])))
            model(x)
            hook.remove()
            assert calls==[99,66,33,0]
        else:
            calls=[]
            assert torch.equal(common,model.from_fields(x,-b,-v))
            q=bank.clone();q[:,:,4:]=-100*bank[:,:,4:]+18
            assert torch.equal(out,model.from_library(x,q))
        dev=(out-live).abs().max().item();legal=(common-out).abs().max().item()
        assert max(dev,legal)<2e-5
        checks[arm]=dict(backbone_labels=calls,from_library_live_max=dev,from_fields_cache_max=legal)
    zero=torch.zeros_like(b)
    assert torch.equal(move(b,zero),zero)
    assert torch.equal(resample_time(x,b,zero),b)
    plus=resample_time(x,b,zero+1);minus=resample_time(x,b,zero-1)
    assert torch.equal(plus[:,:,:-1],b[:,:,1:]) and torch.equal(minus[:,:,0],x[:,:,-1])
    assert torch.equal(minus[:,:,1:],b[:,:,:-1]) and torch.equal(plus[:,:,-1],b[:,:,-1])
    rng=np.random.default_rng(481)
    for i in range(8):
        for arm in rng.permutation(list(methods)):
            model=methods[arm];center=model.center(x,bank)
            actions=[('head',lambda:model.from_center(x,bank,center)),('whole_issue',lambda:model(x))]
            for k,fn in actions:
                torch.cuda.synchronize();start=time.perf_counter();fn();torch.cuda.synchronize()
                rawcost.append(dict(sample=i,arm=arm,mode=k,ms=1000*(time.perf_counter()-start)))
    (HERE/'issue_audit.json').write_text(json.dumps(dict(file=meta[0],checks=checks,identity_warp_exact=True,
            identity_clock_exact=True,integer_time_shift_exact=True,device=torch.cuda.get_device_name()),indent=2)+'\n')
    pd.DataFrame(rawcost).to_csv(HERE/'issue_cost.csv',index=False)


if __name__=='__main__':
    main()
