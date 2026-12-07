"""Measure readout-only latency and verify numerical gradient-cut parity on legal cached inputs."""

from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from detail_state import DetailState, features as detail_features
from fit_detail import OUT as DETAIL, load as detail_load
from fit_direct_control import OUT as DIRECT, DirectQuery
from fit_horizon_state import open_cache, save_receipt
from fit_private import OUT as PRIVATE, ROOT, load, pack
from frame_reference import rate_id
from initial_inputs import KEYS, fields, fold, observed, sources
from run_innovations import read_json

N=42
OUT=ROOT/"readout_benchmark"


def milliseconds(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    data=[]
    for _ in range(32):
        begin=perf_counter()
        fn()
        torch.cuda.synchronize()
        data.append((perf_counter()-begin)*1000)
    med, p10, p90=np.quantile(data,[.5,.1,.9])
    return dict(median_ms=med,p10_ms=p10,p90_ms=p90,n=len(data))


def parameter_count(state):
    return sum(p.numel() for p in state.parameters())


@torch.inference_mode()
def run():
    panels, groups, middle, provenance=sources()
    bank=fields((*panels.values(),middle))
    f=3
    _,_,_,_,legal,_,scope=fold(panels,groups[f],middle,f)
    release=open_cache()["folds"][f]
    assert release["outer_rows"]==legal["rows"][KEYS].to_dict("records")
    point, seed=(release[k].cuda() for k in ("primary_outer","seed_outer"))
    ordinary=pack(legal,bank,point,seed)
    detail=detail_features(legal,observed(legal,bank),seed,point,rate_id(legal,point),74027+f)
    path=PRIVATE/"main"/str(N)/str(f)
    first,second=(load(path/arm,480) for arm in ("recurrent_seed","parallel_seed"))
    fine=detail_load(DETAIL/str(N)/str(f)/"detail_aligned",480)
    direct=DirectQuery().cuda().eval()
    shard=DIRECT/str(N)/str(f)
    weights=shard/"step480.pt"
    assert sha_file(weights)==read_json(shard/"receipt.json")["products"][weights.name]
    direct.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    performance=[]
    parity={}
    for rate,a in legal["rows"].groupby("rate"):
        for count in (1,8):
            indices=a.index.tolist()[:count]
            cues=tuple(t[indices] for t in ordinary)
            exact=tuple(t[indices] for t in detail)
            left=first(*cues,"recurrent_seed")[0]
            right=first(*cues,"recurrent_seed",stop=True)[0]
            gap=(left-right).abs().amax().item()
            assert gap==0
            parity[f"rate{rate}_batch{count}"]=gap
            for name,model,fn in (
                ("recurrent_seed",first,lambda:first(*cues,"recurrent_seed")),
                ("parallel_seed",second,lambda:second(*cues,"parallel_seed")),
                ("immediate_query",direct,lambda:direct(*cues)),
                ("detail_aligned",fine,lambda:fine(*exact,"detail_aligned")),
            ):
                risk=milliseconds(fn)
                performance.append(dict(scope=scope,arm=name,rate=rate,batch_size=count,parameters=parameter_count(model),**risk))
    OUT.mkdir(exist_ok=True)
    report=pd.DataFrame(performance)
    report.to_csv(OUT/"latency.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),inputs=provenance,forward_stop_max_abs_m_s=parity,
                 native_denoises=0,new_confirmation_opened=0,gpu=torch.cuda.get_device_name(0),
                 incl_upstream=False,incl_feature_extraction=False)
    print(report.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
