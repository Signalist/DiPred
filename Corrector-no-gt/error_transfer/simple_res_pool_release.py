"""Package selected heads and replay their stored per-frame development scores."""
import argparse
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT,sha
from .data import Episodes,ROOT
from .full_residual_train import atomic_save
from .simple_res_correspondence import TAG,paths
from .simple_res_dynamics import SCALE
from . import simple_res_pool_long
from .simple_res_pool_forecast import Forecast


def pack_and_replay(seed,budget):
    if budget==480:
        selected=paths("pool_fixed",seed)[0]
        label="pool_fixed"
    else:
        selected=simple_res_pool_long.paths("pool_fixed",seed)[0]
        label="long_pool_fixed"
    ck=torch.load(selected,map_location="cpu")
    path=ROOT/"weights"/f"simple_res_pool_release_{budget}_{seed}.pt"
    bundle=dict(model=ck["model"],scale=SCALE,operator="pool_fixed",budget=budget,seed=seed,step=ck["step"],
                selected_sha256=sha(selected),backbone_sha256=sha(CHECKPOINT))
    atomic_save(bundle,path)
    reference=pd.read_csv(ROOT/"results"/f"{TAG}_{label}_{seed}_windows.csv.gz")
    data=Episodes("dipred","dev")
    case=data.cases(400,"dev")[0]
    seq=data.load([case],400)
    trace=[];traces=[];loads=[];errors=[]
    actual_load=torch.load
    def load(f,*args,**kw):
        loads.append(str(f))
        return actual_load(f,*args,**kw)
    with patch.object(torch,"load",side_effect=load):
        net=Forecast(seed,budget)
        prev=seq[:,:,:20].contiguous()
        def checked(_,args):
            if not trace:
                assert torch.count_nonzero(args[0])==0
            trace.append(int(args[1].item()))
        def observed(t,h,p,r,v):
            nonlocal prev
            assert trace==[99,66,33,0] and torch.equal(prev,h) and torch.equal(p+r,v)
            traces.append(list(trace));trace.clear()
            errors.extend((v-seq[:,:,20+t:40+t]).square().mean((0,1,3,4)).cpu().tolist())
            prev=v
        hook=net.base.net.net.register_forward_pre_hook(checked)
        try:
            out=net(prev,400,observe=observed)
        finally:
            hook.remove()
    assert set(loads)=={str(path),str(CHECKPOINT)} and len(loads)==2 and len(traces)==20
    assert out.shape==(1,2,400,32,64) and torch.equal(out[:,:,-20:],prev)
    q=reference[(reference.file==case["file"])&(reference.origin==case["start"])].sort_values("t")
    assert set(q.weight_sha256)=={sha(selected)}
    expected=q[[f"e{i}" for i in range(1,21)]].values.flatten()
    assert np.allclose(errors,expected,rtol=1e-6,atol=1e-12)
    report=dict(budget=budget,seed=seed,selected_step=ck["step"],selected_sha256=sha(selected),
                release_sha256=sha(path),head_storage_bytes=path.stat().st_size,
                checkpoint_files=[p.split("/")[-1] for p in loads],windows=len(traces),
                calls_per_window=traces[0],self_feedback=True,max_score_difference=float(np.max(np.abs(errors-expected))))
    (ROOT/"results"/f"simple_res_pool_release_{budget}_{seed}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--budgets",type=int,nargs="+",choices=[480,960],default=[480,960])
    p.add_argument("--seeds",type=int,nargs="+",default=[42,7])
    a=p.parse_args()
    for budget in a.budgets:
        for seed in a.seeds:
            pack_and_replay(seed,budget)
