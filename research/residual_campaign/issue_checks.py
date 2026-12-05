"""End-to-end real-window replay and interleaved runtime after checkpoint loading."""
import json
import time

import numpy as np
import pandas as pd
import torch
from common import legal
from issue_field import FieldIssue
from queries import query
from transfer import CACHE,ROOT
from transport import draw


@torch.inference_mode()
def main():
    item=json.loads((ROOT/'transfer_cache.json').read_text())['rows'][0]
    d=torch.load(CACHE/item['cache'],map_location='cuda')
    methods={a:FieldIssue(a) for a in ['joint','local','regions','conditional_time','rbf']}
    x=d['x'];v=d['v'];z=legal(x,d['b'],v)
    rows=[]
    for rep in range(-1,12):
        for arm in np.random.default_rng(rep+1).permutation(list(methods)):
            impl=methods[arm]
            torch.cuda.synchronize();start=time.perf_counter()
            fields=impl.predict(x if rep<0 else x[:1],32,42)
            torch.cuda.synchronize();ms=1000*(time.perf_counter()-start)
            if rep==-1:
                s=impl.law.scale(z)
                noise=impl.law.sample(s,32,torch.Generator(device='cuda').manual_seed(42))
                if arm in ('joint','local'):
                    expected=draw(impl.net,z,s,noise,2)
                elif arm=='regions': expected=impl.net(z,s)+noise
                else: expected=impl.temporal.sample(arm,z,s,noise)
                diff=(fields-(v+expected)).abs()
                assert torch.isfinite(fields).all() and torch.allclose(fields,v+expected,atol=2e-6,rtol=5e-6),(arm,diff.max())
                rows.append(dict(arm=arm,rep=rep,ms=ms,max_abs_replay=float(diff.max()),rms_replay=float(diff.square().mean().sqrt())))
            else: rows.append(dict(arm=arm,rep=rep,ms=ms))
    pd.DataFrame(rows).to_csv(ROOT/'issue_checks.csv',index=False)


if __name__=='__main__':main()
