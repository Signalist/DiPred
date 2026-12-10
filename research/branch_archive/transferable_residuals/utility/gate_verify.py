"""Check source-only fitted gate reproduction and measure end-to-end issue on the same real sample."""
import json
import time
import numpy as np
import pandas as pd
import torch
from hindcast_gate import HindcastGate,ROOT,device
from biv_issue import BIVIssue
from common import load
from fit_state import load_split


@torch.inference_mode()
def main():
    device();issue=BIVIssue()
    x=load_split('source_selection')['x'][:1].cuda()
    data=load('source_selection')
    z=data['z'][:4].cuda();s=issue.scale.scale(z)
    nets={k:HindcastGate(k,42) for k in ['skill','proxy','full','off','global']}
    table=pd.read_csv(ROOT/'utility_hindcast_42_windows.csv.gz')
    check={}
    for k,m in nets.items():
        ref=table[(table.role=='source_selection')&(table.arm==k)].iloc[:4].mse
        err=(data['e'][:4].cuda()-m(z,s)).square().flatten(1).mean(1).cpu().numpy()
        diff=np.max(abs(ref-err))
        assert diff<1e-8,(k,diff)
        check[k]=diff
    (ROOT/'utility_hindcast_issue_check.json').write_text(json.dumps(check,indent=2))
    rows=[];labels=list(nets);rng=np.random.default_rng(87691)
    for rep in range(-3,30):
        for j in rng.permutation(len(labels)):
            arm=labels[j];torch.cuda.synchronize();t=time.perf_counter()
            v,z=issue.strong._prepare(x);out=v+nets[arm](z,issue.scale.scale(z));torch.cuda.synchronize()
            if rep>=0:rows.append(dict(rep=rep,arm=arm,ms=(time.perf_counter()-t)*1000))
    df=pd.DataFrame(rows);df.to_csv(ROOT/'utility_hindcast_timing_raw.csv',index=False)
    df.groupby('arm').ms.agg(median='median',p10=lambda x:x.quantile(.1),p90=lambda x:x.quantile(.9)).to_csv(ROOT/'utility_hindcast_timing.csv')


if __name__=='__main__':main()
