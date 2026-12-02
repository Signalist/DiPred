"""Hold a source-fitted readout fixed and swap the measured error or the linearization point."""
import numpy as np
import pandas as pd
import torch
from .data import Episodes,ROOT,groups
from .full_residual_native_tangent import linearized,wave
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


@torch.inference_mode()
def test():
    ds=Episodes("dipred","dev")
    model=Forecast()
    draw=IssuedDraw(model.gain.path.native.native)
    model.gain.path.native=draw
    tangent=SingleDiffusion(draw.native)
    weights={}
    for seed in (42,7):
        with np.load(ROOT/"weights"/f"full_residual_tangent_context_{seed}.npz") as fitted:
            for t in (20,80):
                weights[seed,t]=torch.tensor(fitted[f"t{t}_fold5_native"],device="cuda").double().T
    rows=[]
    for batch in groups(ds.cases(200,"dev"),2):
        assert batch[0]["file"]==batch[1]["file"] and [r["start"] for r in batch]==[0,400]
        s=ds.load(batch,100)
        snapshots=[]
        def issued(t,h,p):
            snapshots.append((h,draw.field,p))
        model(s[:,:,:20].contiguous(),100,observe=issued)
        for t in (20,80):
            h,b,p=snapshots[t//20]
            e=s[:,:,20+t:40+t]-p
            prev=wave(s[:,:,t:t+20]-h)
            _,own=linearized(tangent.draw,h,prev)
            _,other=linearized(tangent.draw,h.flip(0),prev)
            # Each batch consists of the two disjoint origins of the same file.
            for kind,response in (("matched",own),("other_history",other),
                                  ("other_error",other.flip(0)),("other_both",own.flip(0))):
                z=torch.cat([wave(v).flatten(1,2) for v in (p,b,response)],1).flatten(2).double()
                for seed in (42,7):
                    pred=(weights[seed,t]@z).reshape_as(e)
                    gain=e.double().square()-(e.double()-pred).square()
                    cols=torch.stack([e.square().mean((1,2,3,4)),gain.mean((1,2,3,4))],1).cpu().tolist()
                    for r,(mse,delta) in zip(batch,cols):
                        rows.append(dict(seed=seed,t=t,arm=kind,file=r["file"],condition=r["re"],origin=r["start"],
                                         mse=mse,gain=delta))
    return pd.DataFrame(rows)


if __name__=="__main__":
    configure("cuda")
    p=ROOT/"results"
    d=test()
    d.to_csv(p/"full_residual_tangent_origin_records.csv",index=False)
    keys=["seed","t","arm"]
    re=d.groupby(keys+["condition","file"])[["mse","gain"]].mean().groupby(keys+["condition"]).mean()
    macro=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s=pd.concat((re,macro)).reset_index()
    s["gain_pct"]=100*s.gain/s.mse
    s.to_csv(p/"full_residual_tangent_origin_summary.csv",index=False)
    print(s.query('condition=="equal_Re"').pivot_table(index=["seed","t"],columns="arm",values="gain_pct").round(3))
