"""Count the actual native forward passes; verify cached and raw one-trajectory issue."""
import json
import time
import numpy as np
import pandas as pd
import torch
from plaus_data import HERE,device
from issued import stream,bundle
from issue_plaus import PlausibilityIssue
from fit_direction import restore
from local_energy import LocalEnergy
from plaus_net import matched_power
from action import tile,lift,rms


def bench(fn):
    torch.cuda.synchronize();t=time.perf_counter();out=fn();torch.cuda.synchronize()
    return out,1e3*(time.perf_counter()-t)


def main():
    device();pay,r=next(iter(stream('source_selection')))
    x,b,v,y=[pay[k][:1].cuda() for k in ('x','b','v','y')]
    bank=bundle('source_selection')['data'][1][:1].cuda()
    arms=['mixed','local','direct_plain','temporal','confidence']
    suite={a:PlausibilityIssue(a) for a in arms}
    center=suite['mixed'].center(x,bank)
    report={};times=[];rng=np.random.default_rng(115)
    for arm,obj in suite.items():
        plain=obj.from_center(x,bank,center);common=obj.from_fields(x,b,v);real=obj(x)
        with torch.inference_mode():
            nested=obj.from_center(x,bank,center)
        assert torch.equal(plain,nested)
        assert torch.allclose(plain,common,rtol=.002,atol=3e-5) and torch.allclose(plain,real,rtol=.002,atol=3e-5)
        ids=[];hook=obj.native.native.net.net.register_forward_pre_hook(lambda m,i:ids.append(int(i[1][0])))
        obj(x);hook.remove();assert ids==[99,66,33,0]
        report[arm]=dict(stages=ids,live_vs_cached_max=(real-plain).abs().max().item(),
                         nested_inference_difference=(nested-plain).abs().max().item(),cached_vs_triplet_max=(common-plain).abs().max().item(),
                         critic_vjp=int(arm in ('mixed','local','confidence')))
    for i in range(5):
        for arm in rng.permutation(arms):
            obj=suite[arm]
            for key,fn in [('head',lambda:obj.from_center(x,bank,center)),('whole',lambda:obj(x))]:
                _,dt=bench(fn);times.append(dict(trial=i,arm=arm,mode=key,ms=dt))
    (HERE/'issue_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    pd.DataFrame(times).to_csv(HERE/'timing.csv',index=False)


if __name__=='__main__':main()
