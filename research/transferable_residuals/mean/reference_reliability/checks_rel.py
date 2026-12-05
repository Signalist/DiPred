import json
import time
import numpy as np
import pandas as pd
from issue_rel import ReliabilityIssue,from_freeze
from risk_net import torch,HERE
from fit_state import device,load_split
@torch.inference_mode()
def main():
    device();x=load_split('source_selection')['x'][:1].cuda()
    issue=ReliabilityIssue(family='base');q=issue.biv.predict(x)
    const=torch.ones_like(x)*.041
    delta=issue.net(const,const)-const
    origin=issue.net(x,q)
    shift=torch.tensor([.07,-.02],device='cuda')[None,:,None,None,None]
    moved=issue.net(x+shift,q+shift)
    assert delta.abs().max()<1e-7 and (moved-shift-origin).abs().max()<1e-6
    rows=[]
    pop=from_freeze(42,'population')
    calls={'biv':lambda:issue.biv.predict(x),'complete':lambda:issue.predict(x),
           'risk_postprocess':lambda:issue.net(x,q),'population_postprocess':lambda:pop(x,q),
           'observed_mean':lambda:x.mean(2,keepdim=True).expand_as(x)}
    rng=np.random.default_rng(621)
    for rep in range(-4,32):
        for label in rng.permutation(list(calls)):
            torch.cuda.synchronize();start=time.perf_counter();out=calls[label]();torch.cuda.synchronize()
            if rep>=0:rows.append(dict(rep=rep,arm=label,ms=1000*(time.perf_counter()-start)))
            assert torch.isfinite(out).all()
    pd.DataFrame(rows).to_csv(HERE/'timing.csv',index=False)
    (HERE/'checks.json').write_text(json.dumps(dict(identity=float(delta.abs().max()),shift_covariance_max=float((moved-shift-origin).abs().max()),
        observed_shape=list(x.shape),trajectories=1,denoising_evaluations=4),indent=2)+'\n')
if __name__=='__main__':main()
