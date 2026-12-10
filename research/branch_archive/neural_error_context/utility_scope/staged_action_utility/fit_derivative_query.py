"""Fit unrestricted continuations with matched ordered forecast-difference queries."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from audit_coverage import write
from causal_transport import CausalHead, OUT as PREVIOUS, banks, fit
from context_data import SIGNED
from fit_block_state import SEEDS
from fit_continuous import STAGES
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, points, save, trusted
from fit_shear_transfer import OUT as SCHEDULE
from kinematics_data import digest
from score_phase import pairs

from build_action_folds import HERE

OUT = HERE/"derivative_query"
ARMS = ("native_differences","reversed_differences","history_differences","issued_point_differences")
DIRECT="causal_direct"
OLDER = HERE.parent/"continuous_projected_state"/"initial_field"
METRICS = ("mse","first","early5","late5","dynamic","lag1","lag4","mean_field","fluctuation","fluct_corr")


def diff(x, degree):
    suffix = x.diff(n=degree,dim=2)
    return torch.cat((torch.zeros_like(x[:,:,:degree]),suffix),2)


def match(x, reference):
    a,b=(u.norm(dim=1,keepdim=True) for u in (x,reference))
    return torch.where(a>1e-12,x*b/a.clamp_min(1e-12),-reference)


@torch.no_grad()
def variants(p):
    q=p.features.phase
    native=q.phase[SIGNED].sinh()
    history=q.phase["history_phase"].sinh()
    base=F.avg_pool3d(p.anchor,(1,4,4))/q.scale
    outputs,statistics={},[]
    for arm in ARMS:
        added=[]
        for j in (1,2):
            v=diff(native,j)
            if arm=="native_differences":
                u=v
            elif arm=="reversed_differences":
                raw=torch.cat((torch.zeros_like(v[:,:,:j]),v[:,:,j:].flip((2,))),2)
                u=match(raw,v)
            elif arm=="history_differences":
                u=match(diff(history,j),v)
            else:
                u=match(diff(base,j),v)
            assert not u[:,:,:j].count_nonzero()
            torch.testing.assert_close(u.norm(dim=1),v.norm(dim=1),atol=5e-7,rtol=1e-5)
            a=(u-v).square().mean((1,2,3,4)).sqrt()
            n=(u.norm(dim=1)-v.norm(dim=1)).abs().flatten(1).max(1).values
            statistics.append(dict(arm=arm,degree=j,rms=float(a.mean()),largest_norm_error=float(n.max())))
            added.append(u.asinh())
        representation=torch.cat((q.shared[:,:-2],*added,q.shared[:,-2:]),1)
        f=replace(q,shared=representation)
        outputs[arm]=replace(p,features=replace(p.features,phase=f))
        assert outputs[arm].anchor is p.anchor and f.support is q.support
    return outputs,pd.DataFrame(statistics)


def prepare():
    p,w,y,known,identity=banks()
    source,s=variants(p)
    audit=[s.assign(scope="fit")]
    dev={a:[] for a in ARMS}
    for rows,b,scope in known:
        views,summary=variants(scope)
        audit.append(summary.assign(scope=rows.domain.iloc[0]+"/"+rows.panel.iloc[0]))
        for a,v in views.items():
            dev[a].append((rows,b,v))
    pd.concat(audit,ignore_index=True).to_csv(OUT/"input_invariants.csv",index=False)
    spec=OUT/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"QUERY_PROTOCOL.md"),data=identity,
                    input_audit=digest(OUT/"input_invariants.csv")))
    return source,w,y,dev,digest(spec)


def run(seed,data,w,y,known,key):
    root=OUT/str(seed)
    root.mkdir(exist_ok=True)
    schedule=SCHEDULE/str(seed)
    trusted(schedule,"draws.csv.gz")
    draw=pd.read_csv(schedule/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    salt=root/"definition.json"
    write(salt,dict(prepare=key,draw=digest(schedule/"draws.csv.gz"),seed=seed))
    raw,records=[],{}
    for arm in ARMS:
        prior=root/arm
        p=data[arm]
        fit(prior,p,y,w,draw,DIRECT,seed,digest(salt))
        records[arm]=digest(prior/"receipt.json")
        for step in STAGES:
            trusted(prior,f"step{step}.pt")
            model=CausalHead(p.features.phase.shared.shape[1]).cuda().eval()
            model.load_state_dict(torch.load(prior/f"step{step}.pt",map_location="cpu",weights_only=True))
            with torch.inference_mode():
                for r,b,q in known[arm]:
                    idx=torch.arange(len(r),device=q.anchor.device)
                    issue=torch.cat([model(q,g,DIRECT)[0].cpu() for g in idx.split(12)])
                    base=q.anchor.cpu()
                    assert torch.equal(issue[:,:,0],base[:,:,0])
                    output_rows(raw,r,arm,step,seed,issue,b["y"],base)
        print(seed,arm,"complete",flush=True)
    pd.DataFrame(raw).to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(root,fit=records,definition=digest(salt),updates=len(ARMS)*len(draw),new_native_denoises=0,
         new_confirmation_opened=0)


def score(seeds):
    trusted(OLDER,"physical_leads.csv.gz")
    ref=pd.read_csv(OLDER/"physical_leads.csv.gz",low_memory=False)
    ref=ref[ref.arm.eq("early_axis_scalar")]
    series=[]
    for seed in seeds:
        for folder,file in ((OUT/str(seed),"physical_leads.csv.gz"),(PREVIOUS/str(seed),"causal_direct_physical.csv.gz")):
            trusted(folder,file)
            series.append(pd.read_csv(folder/file,low_memory=False))
        for step in STAGES:
            series.append(ref.assign(seed=seed,checkpoint=step))
    raw=pd.concat(series,ignore_index=True)
    assert raw.groupby(["input_sha256","arm","seed","checkpoint"]).lead.nunique().eq(20).all()
    grouping=["domain","panel","checkpoint","seed","arm","file"]
    p=points(raw).assign(seed=lambda z:z.seed.astype(str)).groupby(grouping)[list(METRICS)].mean().reset_index()
    v=pd.concat((p,p.assign(seed="mean_seed").groupby(grouping)[list(METRICS)].mean().reset_index()),ignore_index=True)
    v.to_csv(OUT/"files.csv.gz",index=False,compression=GZIP)
    v.groupby(grouping[:-1])[list(METRICS)].mean().reset_index().to_csv(OUT/"absolute.csv",index=False)
    raw[raw.checkpoint.eq(480)].groupby(["domain","panel","arm","lead","file"]).mse.mean().groupby(level=[0,1,2,3]).mean().reset_index().to_csv(
        OUT/"curves.csv",index=False)
    result,rng=[],np.random.default_rng(580928)
    for (d,p,step,seed),scope in v.groupby(grouping[:4]):
        z=scope.set_index(["arm","file"])
        a=z.xs(ARMS[0],level="arm")
        for name in (*ARMS[1:],DIRECT,"early_axis_scalar"):
            b=z.xs(name,level="arm")
            assert a.index.equals(b.index)
            np.testing.assert_allclose(a["first"],b["first"],atol=1e-10,rtol=2e-6)
            for col in METRICS[:-1]:
                q=pairs(a,b,col,rng)
                if q:
                    result.append(dict(domain=d,panel=p,checkpoint=step,seed=seed,arm=ARMS[0],reference=name,metric=col,**q))
    summary=pd.DataFrame(result)
    summary.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=digest(Path(__file__)),refs=digest(OLDER/"receipt.json"),seeds=seeds,
         fits={i:digest(OUT/str(i)/"receipt.json") for i in seeds},new_native_denoises=0,new_confirmation_opened=0)
    print(summary.query('domain!="source" and seed=="mean_seed" and checkpoint==480 and metric in ["mse","dynamic","lag1"]')[
          ["panel","reference","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=[42])
    a=p.parse_args()
    setup()
    OUT.mkdir(exist_ok=True)
    common=prepare()
    for seed in a.seeds:
        run(seed,*common)
    score(a.seeds)
