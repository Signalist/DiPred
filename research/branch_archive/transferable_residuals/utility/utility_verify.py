"""Observed-only equivalence to cached direction issue and synchronized interleaved online time."""
import json
import time
import numpy as np
import pandas as pd
import torch
from issue_basis import ROOT,UNIT
from fit_state import load_split
from utility_issue import UtilityIssue,UtilityReadout
from utility_fit import device,preload
from issue_basis import ROOT


@torch.inference_mode()
def main():
    device()
    raw=load_split('source_selection');d=preload('source_selection')
    x=raw['x'][:1].cuda()
    assert raw['rows']==d[4]
    # Share identical frozen instances and preparation code across alternatives while timing each separately.
    issue=UtilityIssue('evolution','wide',42)
    cheaper=UtilityReadout('evolution','direct',42)
    kin=UtilityReadout('kinematic','wide',42)
    old=UtilityReadout('original_directions','wide',42)
    v,z=issue.direct._prepare(x)
    w,s=issue.proposer(z)
    from common import load
    cv=load('source_selection')['base'][:1].cuda()
    cz,cw,cs=[p[:1] for p in d[:3]]
    values=dict(wide_max=(cw-w).abs().max().item(),strong_max=(cv-v).abs().max().item())
    def make(arm):
        v,z=issue.direct._prepare(x)
        if arm=='strong':return v
        if arm=='direct_evolution':return v+cheaper(z)
        w,s=issue.proposer(z)
        if arm=='wide':return v+w
        if arm=='uniform':return v+.5*(w-z[:,-40:].reshape_as(w)*UNIT)
        return v+({'wide_evolution':issue.head,'wide_kinematic':kin,'wide_original':old}[arm])(z,w,s)
    for name,h in [('wide_evolution',issue.head),('wide_kinematic',kin),('direct_evolution',cheaper)]:
        expected=cv+h(cz,cw,cs)
        actual=make(name)
        err=(actual-expected).abs().max().item()
        assert err<1e-4,(name,err)
        values[name+'_cached_max']=err
    (ROOT/'utility_issue_checks.json').write_text(json.dumps(values,indent=2))
    arms=['strong','wide','uniform','direct_evolution','wide_evolution','wide_kinematic','wide_original']
    rng=np.random.default_rng(6431);records=[]
    for rep in range(-3,25):
        for j in rng.permutation(len(arms)):
            torch.cuda.synchronize();start=time.perf_counter();res=make(arms[j]);torch.cuda.synchronize()
            if rep>=0:records.append(dict(rep=rep,arm=arms[j],ms=1000*(time.perf_counter()-start)))
            del res
    t=pd.DataFrame(records)
    t.to_csv(ROOT/'utility_timing_raw.csv',index=False)
    t.groupby('arm').ms.agg(median='median',p10=lambda s:s.quantile(.1),p90=lambda s:s.quantile(.9)).to_csv(ROOT/'utility_timing.csv')


if __name__=='__main__':main()
