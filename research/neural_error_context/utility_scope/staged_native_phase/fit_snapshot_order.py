"""Compare exact signed-map order with an intact-snapshot permutation."""

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from audit_exact_originals import draws, interval
from causal_transport import CausalHead, OUT as REFERENCE, banks, fit
from context_data import SIGNED
from fit_block_state import SEEDS
from fit_continuous import STAGES, edges
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, points, save, trusted
from fit_shear_transfer import OUT as SCHEDULE
from kinematics_data import digest
from score_phase import pairs

from fit_phase_order import HERE, METRICS

OUT = HERE/"snapshot_order"
CONTROL = "permuted_signed_snapshots"
DIRECT = "causal_direct"
ORDER = tuple(np.arange(20).reshape(4,5).T.reshape(-1).tolist())


@torch.no_grad()
def transform(p):
    q=p.features.phase
    phase=q.phase[SIGNED]
    shifted=phase[:,:,list(ORDER)]
    assert torch.equal(shifted[:,:,np.argsort(ORDER)],phase) and not torch.equal(phase,shifted)
    x,y=(z.double().sinh()*q.scale for z in (phase,shifted))
    torch.testing.assert_close(x.mean(2),y.mean(2),atol=1e-10,rtol=1e-7)
    axes=(1,2,3,4)
    terms=dict(rms=(x-y).square().mean(axes).sqrt(),original_rms=x.square().mean(axes).sqrt(),
               original_lag1=x.diff(dim=2).square().mean(axes),query_lag1=y.diff(dim=2).square().mean(axes))
    stats=pd.DataFrame({name:z.cpu().numpy() for name,z in terms.items()})
    altered=replace(q,phase={**q.phase,SIGNED:shifted})
    return replace(p,features=replace(p.features,phase=altered)),stats


def prepare():
    p,w,y,known,identity=banks()
    source,terms=transform(p)
    tables=[terms.assign(scope="source_fit")]
    data=[]
    for r,b,q in known:
        x,stats=transform(q)
        labels=r[["domain","panel","file","input_sha256"]].reset_index(drop=True)
        tables.append(pd.concat((labels,stats),axis=1).assign(scope="opened"))
        data.append((r,b,x))
    pd.concat(tables,ignore_index=True).to_csv(OUT/"invariants.csv.gz",index=False,compression=GZIP)
    p=OUT/"definition.json"
    write(p,dict(code=digest(HERE/"fit_snapshot_order.py"),protocol=digest(HERE/"SNAPSHOT_PROTOCOL.md"),
                 data=identity,permutation=ORDER,invariants=digest(OUT/"invariants.csv.gz")))
    return source,w,y,data,digest(p)


def run(seed,p,w,y,known,definition):
    d=OUT/str(seed)
    d.mkdir(exist_ok=True)
    schedule=SCHEDULE/str(seed)
    trusted(schedule,"draws.csv.gz")
    sample=pd.read_csv(schedule/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    spec=d/"definition.json"
    write(spec,dict(common=definition,draw=digest(schedule/"draws.csv.gz"),seed=seed))
    folder=d/CONTROL
    fit(folder,p,y,w,sample,DIRECT,seed,digest(spec))
    products,transition=[],[]
    for step in STAGES:
        trusted(folder,f"step{step}.pt")
        net=CausalHead(p.features.phase.shared.shape[1]).cuda().eval()
        net.load_state_dict(torch.load(folder/f"step{step}.pt",weights_only=True,map_location="cpu"))
        with torch.inference_mode():
            for r,b,q in known:
                idx=torch.arange(len(r),device=q.anchor.device)
                v=torch.cat([net(q,j,DIRECT)[0].cpu() for j in idx.split(12)])
                assert torch.equal(v[:,:,0],q.anchor[:,:,0].cpu())
                output_rows(products,r,CONTROL,step,seed,v,b["y"],q.anchor.cpu())
                transition.extend(edges(r,q.anchor.cpu(),v,b["y"],CONTROL,step,seed))
    pd.DataFrame(products).to_csv(d/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(transition,ignore_index=True).to_csv(d/"edges.csv.gz",index=False,compression=GZIP)
    save(d,definition=digest(spec),updates=len(sample),fit=digest(folder/"receipt.json"),
         new_native_denoises=0,new_confirmation_opened=0)
    print(seed,CONTROL,"complete",flush=True)


def score(seeds):
    parts=[]
    for seed in seeds:
        for d,f in ((OUT/str(seed),"physical_leads.csv.gz"),(REFERENCE/str(seed),"causal_direct_physical.csv.gz")):
            trusted(d,f)
            parts.append(pd.read_csv(d/f,low_memory=False))
    data=pd.concat(parts,ignore_index=True)
    assert data.groupby(["input_sha256","seed","arm","checkpoint"]).lead.nunique().eq(20).all()
    group=["domain","panel","checkpoint","seed","arm","file"]
    files=points(data).assign(seed=lambda z:z.seed.astype(str)).groupby(group)[METRICS].mean().reset_index()
    together=pd.concat((files,files.assign(seed="mean_seed").groupby(group)[METRICS].mean().reset_index()),ignore_index=True)
    together.to_csv(OUT/"files.csv.gz",index=False,compression=GZIP)
    q,exact,rng=[],{},np.random.default_rng(425976)
    for (domain,panel,step,seed),b in together.groupby(group[:4]):
        indexed=b.set_index(["arm","file"])
        a,c=(indexed.xs(u,level="arm") for u in (DIRECT,CONTROL))
        assert a.index.equals(c.index)
        np.testing.assert_allclose(a["first"],c["first"],atol=1e-10,rtol=2e-6)
        for m in METRICS[:-1]:
            z=pairs(a,c,m,rng)
            if z and domain!="source" and seed=="mean_seed":
                n=len(a)
                if n not in exact:
                    exact[n]=draws(n)
                lo,hi=interval(a[m].to_numpy(),c[m].to_numpy(),*exact[n])
                z.update(group_lo=lo,group_hi=hi)
            if z:
                q.append(dict(domain=domain,panel=panel,checkpoint=step,seed=seed,arm=DIRECT,reference=CONTROL,metric=m,**z))
    result=pd.DataFrame(q)
    result.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=digest(HERE/"fit_snapshot_order.py"),seeds=seeds,
         fits={s:digest(OUT/str(s)/"receipt.json") for s in seeds},new_native_denoises=0,new_confirmation_opened=0)
    print(result.query('domain!="source" and checkpoint==480 and seed=="mean_seed" and metric in ["mse","dynamic","lag1"]')
          [["panel","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=list(SEEDS))
    args=cli.parse_args()
    setup()
    OUT.mkdir(exist_ok=True)
    source=prepare()
    for seed in args.seeds:
        run(seed,*source)
    score(args.seeds)
