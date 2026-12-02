"""Score offline same-noise error labels after both legal forecasts have been released."""
import json

import pandas as pd
import torch

from .data import Episodes,ROOT,groups
from .full_residual import Forecast,draw
from wake_audit.evaluate import configure


@torch.inference_mode()
def analyse():
    ds=Episodes("dipred","dev")
    policies={obj:Forecast(32,"temporal",obj,42) for obj in ("direct","split")}
    rows_out=[]
    total=0
    gap=0.
    for rows in groups(ds.cases(200,"dev"),4):
        seq=ds.load(rows,200)
        x=seq[:,:,:20].contiguous()
        issued={}
        for obj,net in policies.items():
            ctx=net.net.prepare(x)
            h=x
            blocks=[]
            for t in range(0,200,20):
                b=draw(net.base,h)
                a,c=net.net(ctx,h,b,t)
                h=(b+a+c).contiguous()
                blocks.append((b,a,c,h))
            issued[obj]=blocks
        # The predictions above are final. Share exact measured-history labels
        # between the two diagnostics only, with a separate evaluation call count.
        for j,t in enumerate(range(0,200,20)):
            clean=issued["direct"][0][0] if t==0 else policies["direct"].base(seq[:,:,t:t+20].contiguous())
            if t:total+=4*len(rows)
            y=seq[:,:,20+t:40+t]
            for obj,blocks in issued.items():
                b,a,c,v=blocks[j]
                rm=y-clean
                rh=clean-b
                gap=max(gap,float((y-b-rm-rh).abs().max()))
                if not t:assert rh.abs().max()==0
                q=[rm.square(),rh.square(),2*rm*rh,(y-b).square(),(y-v).square(),(a+c).square()]
                names=["model_power","history_power","two_cross","total_power","issued_mse","correction_power"]
                if obj=="split":
                    q.extend(((a-rm).square(),(c-rh).square(),a.square(),c.square(),2*a*c))
                    names.extend(("model_head_mse","history_head_mse","model_estimate_power","history_estimate_power","pred_two_cross"))
                per_case=torch.stack([z.mean((1,2,3,4)) for z in q],1).cpu().tolist()
                for r,vals in zip(rows,per_case):
                    rows_out.append(dict(arm=obj,t=t,condition=r["re"],file=r["file"],origin=r["start"],**dict(zip(names,vals))))
    assert gap<1e-6
    df=pd.DataFrame(rows_out)
    df.to_csv(ROOT/"results/full_residual_split_diagnostic.csv.gz",index=False)
    v=df[df.t>=20].groupby(["arm","condition","file"]).mean(numeric_only=True).groupby(["arm","condition"]).mean().groupby("arm").mean()
    stats=dict(extra_evaluation_sample_denoiser_calls=total,max_abs_identity_gap=gap,
               source_training_cache_read=False,equal_re_21_200=v.drop(columns=["origin","t"]).T.to_dict())
    for record in stats["equal_re_21_200"].values():
        for key in list(record):
            if pd.isna(record[key]):del record[key]
    (ROOT/"results/full_residual_split_diagnostic.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    print(stats,flush=True)


if __name__=="__main__":
    configure("cuda")
    analyse()
