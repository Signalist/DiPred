"""Train signed and displaced observed-error context with the same pooled data."""

import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_packets import numeric_inputs
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

from coverage_data import make_fold, open_pools
from field_data import support_fields
from spatial_model import haar
import train_coverage as run


HERE=run.HERE
OUT=run.OUT/"error_context"
ARMS=("signed_support","shifted_support")
REF="mixed_w16"
BASE="frozen_spatial"


@torch.no_grad()
def channels(q,x,helper):
    z=torch.cat(support_fields(x.cuda(),helper),dim=1)/q["scale"]
    a=haar(z)
    b=haar(z.roll((x.shape[-2]//4,x.shape[-1]//2),dims=(-2,-1)))
    torch.testing.assert_close(a.square().sum((1,3,4)),b.square().sum((1,3,4)),rtol=4e-6,atol=2e-7)
    result={}
    for name,ctx in zip(ARMS,(a,b)):
        feat=q["query"].clone()
        assert torch.count_nonzero(feat[:,48:80])==0 and ctx.shape[1]==32
        feat[:,48:80]=ctx.expand(-1,-1,20,-1,-1)
        result[name]={**q,"query":feat}
    return result


def report(p):
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),
               late5=p.mse.where(p.lead.ge(16)))
    rows=[]
    for step,f in p.groupby("checkpoint"):
        groups=[("full",f),*((f"rate{k}",v) for k,v in f.groupby("rate")),
                *((f"matched{k}",v) for k,v in shared_clock(f).groupby("rate"))]
        for clock,q in groups:
            metrics=("mse",) if clock.startswith("matched") else ("mse","first","early5","late5","dynamic","lag1","lag4")
            by_file=files(q,["arm"],metrics)
            for m in metrics:
                d=by_file[m].unstack("arm")
                for a,b in ((ARMS[0],REF),(ARMS[0],ARMS[1]),(ARMS[0],BASE),(ARMS[1],REF),(REF,BASE)):
                    value=boot(d[[a,b]],gain)
                    rows.append(dict(checkpoint=step,clock=clock,metric=m,arm=a,reference=b,**value))
    return pd.DataFrame(rows)


def main():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    helper=Support()
    data=open_pools(helper)
    issued,_,_=numeric_inputs()
    rows=[]
    for g in sorted(data[4]["meta"].group.unique()):
        pools,held,ledger,meta,chosen,_=make_fold(data,helper,g)
        ref=run.OUT/str(int(g))
        r=trusted(ref,"training_rows.csv")
        pd.testing.assert_frame_equal(ledger,pd.read_csv(ref/"training_rows.csv"),check_dtype=False)
        trusted(ref,"slots_mixed.csv")
        draw=pd.read_csv(ref/"slots_mixed.csv",header=None).to_numpy()
        past=torch.cat((issued["x"][chosen["current"]],data[1]["x"][chosen["old"]]),dim=0)
        q=channels(pools["mixed"],past,helper)
        k=channels(held,issued["x"][chosen["held"]],helper)
        scale=float(run.risk(pools["current"]["target"]-pools["current"]["base"]).mean())
        assert scale==r["fold_scale"]
        dest=OUT/str(int(g))
        forecasts={}
        for model in ARMS:
            forecasts[model]=run.fit(q[model],k[model],16,draw,scale,run.STEPS,dest/model)
            print(g,model,"trained",flush=True)
        p=run.score(held,meta,run.STEPS,forecasts)
        p.to_csv(dest/"leads.csv.gz",index=False,compression=GZIP)
        old=pd.read_csv(ref/"leads.csv.gz")
        keys=["file","group","boundary","origin","rate","checkpoint","seed","lead"]
        x=p[p.arm.eq(BASE)].merge(old[old.arm.eq(BASE)],on=keys,validate="one_to_one")
        assert len(x)==len(meta)*20*len(run.STEPS)
        np.testing.assert_allclose(x.mse_x,x.mse_y,rtol=6e-7,atol=2e-9)
        save(dest,held_group=int(g),coverage=filestamp(ref/"receipt.json"),slots=filestamp(ref/"slots_mixed.csv"),
             shared_scale=scale,held_windows=len(meta),new_native_denoises=0,new_confirmation_opened=0)
        rows.extend((p,old[old.arm.eq(REF)]))
    p=pd.concat(rows,ignore_index=True)
    assert len(p)==52*20*len(run.STEPS)*4
    p.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    t=report(p)
    t.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"SIGNED_CONTEXT_PROTOCOL.md"),
         coverage=filestamp(run.OUT/"receipt.json"),folds=len(rows)//2,
         new_native_denoises=0,new_confirmation_opened=0)
    print(t.query('clock=="full" and metric=="mse"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
