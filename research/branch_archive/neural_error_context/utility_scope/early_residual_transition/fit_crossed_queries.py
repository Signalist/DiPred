"""Cross raw Native and history queries at fixed learned initial predictions."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from audit_exact_originals import draws, interval
from block_data import assemble
from causal_transport import OUT as CAUSAL, CausalHead, fit
from context_data import SIGNED
from fit_block_state import SEEDS
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, points, save, trusted
from fit_shear_transfer import OUT as SCHEDULE
from fit_transport_state import transport
from kinematics_data import digest
from prepare_initial_field import OUT as INITIAL, profile
from strict_motion import motion_only

from fit_history_route import OUT as HISTORY, observed_views, first_state, build, risks
from fit_local_transition import HERE, STAGES

OUT = HERE / "crossed_query"
HISTORY_NATIVE = "history_stage_raw_native"
NATIVE_HISTORY = "native_stage_history_query"
ARMS = (HISTORY_NATIVE,NATIVE_HISTORY)
CONT = "causal_direct"
REFS = {HISTORY_NATIVE:"history_staged", NATIVE_HISTORY:"causal_direct"}
METRICS = ["mse","first","early5","late5","dynamic","mean_field","lag1","lag4"]


@torch.no_grad()
def replace_query(rows,fields,p,history,query):
    original = p.features.phase
    supplied = {"x":fields["x"], "error":fields["error"], "native":query,
                "strict_history":history, "stage_input_point":p.features.anchor}
    candidate = motion_only(supplied,rows,"stage_input_point")
    assert torch.equal(candidate.scale,original.scale)
    assert torch.equal(candidate.support[SIGNED],original.support[SIGNED])
    assert torch.equal(candidate.anchor,original.anchor)
    merged = torch.cat((candidate.shared,original.shared[:,-2:]),1)
    assert merged.shape==original.shared.shape
    for a,b in ((merged[:,:6],original.shared[:,:6]),(merged[:,8:12],original.shared[:,8:12]),
                (merged[:,14:],original.shared[:,14:])):
        assert torch.equal(a,b)
    assert not torch.equal(merged,original.shared)
    candidate = replace(candidate,shared=merged)
    return replace(p,features=replace(p.features,phase=candidate))


def curves(rows):
    trusted(INITIAL,"source_moments.csv.gz")
    trusted(INITIAL,"scalar_profile.csv")
    moments = pd.read_csv(INITIAL/"source_moments.csv.gz",low_memory=False)
    fold = moments[moments.lead.eq(1)].set_index("input_sha256").fold.loc[rows.input_sha256].to_numpy()
    p = np.empty((len(rows),20),dtype=np.float32)
    for j in range(3):
        p[fold==j] = profile(moments[moments.fold.ne(j)]).to_numpy()
    return p,pd.read_csv(INITIAL/"scalar_profile.csv").coefficient.to_numpy()


def data():
    (rows,fields,ends),held,alpha,scale,identity = assemble()
    import json

    files = SCHEDULE/"42"/"definition.json"
    anchor = json.loads(files.read_text())["anchor"]
    trusted(INITIAL,"fields.pt")
    initial = torch.load(INITIAL/"fields.pt",map_location="cpu",weights_only=True)
    assert rows.input_sha256.tolist()==initial["source_input_sha256"]
    c, c_dev = curves(rows)
    last = transport(rows,fields,ends,initial["source_estimate"],alpha,anchor,c)
    views = observed_views(rows,fields,ends[0])
    history, first_model, history_profile = first_state(rows,fields,views,digest(HISTORY/"definition.json"))

    native_masked = replace_query(rows,fields,last,ends[0],ends[0])
    history_native = replace_query(rows,fields,history,ends[0],fields["native"])
    known = {HISTORY_NATIVE:[],NATIVE_HISTORY:[]}
    from probe_observability import score
    for (r,b,points),(ids,early) in zip(held,initial["held"]):
        assert r.input_sha256.tolist()==ids
        p = transport(r,b,points,early,alpha,anchor,c_dev)
        known[NATIVE_HISTORY].append((r,b,replace_query(r,b,p,points[0],points[0])))
        q = observed_views(r,b,points[0])
        p = build(q,score(first_model,q[-2],q[-1]),history_profile)
        known[HISTORY_NATIVE].append((r,b,replace_query(r,b,p,points[0],b["native"])))
    spec = OUT/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"CROSS_PROTOCOL.md"),data=identity,
                    source_native_first=digest(INITIAL/"receipt.json"),
                    source_history_first=digest(HISTORY/"first"/"receipt.json"),
                    history_code=digest(HERE/"fit_history_route.py"), scales=scale))
    return {HISTORY_NATIVE:history_native,NATIVE_HISTORY:native_masked},fields["y"].cuda(),risks(rows,scale),known,digest(spec)


def run(seed,banks,y,w,known,spec):
    root = OUT/str(seed)
    root.mkdir(exist_ok=True)
    original=SCHEDULE/str(seed)
    trusted(original,"draws.csv.gz")
    draw=pd.read_csv(original/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    definition=root/"definition.json"
    write(definition,dict(parent=spec,seed=seed,batch=digest(original/"draws.csv.gz"),
                          native=digest(CAUSAL/str(seed)/"receipt.json"),history=digest(HISTORY/str(seed)/"receipt.json")))
    fit_stamps,raw={},[]
    for arm in ARMS:
        p=banks[arm]
        folder=root/arm
        fit(folder,p,y,w,draw,CONT,seed,digest(definition))
        fit_stamps[arm]=digest(folder/"receipt.json")
        for check in STAGES:
            trusted(folder,f"step{check}.pt")
            head=CausalHead(p.features.phase.shared.shape[1]).cuda().eval()
            head.load_state_dict(torch.load(folder/f"step{check}.pt",weights_only=True,map_location="cpu"))
            with torch.inference_mode():
                for r,b,v in known[arm]:
                    ix=torch.arange(len(r),device=v.anchor.device)
                    point=torch.cat([head(v,i,CONT)[0].cpu() for i in ix.split(12)])
                    base=v.anchor.cpu()
                    assert torch.equal(point[:,:,0],base[:,:,0])
                    output_rows(raw,r,arm,check,seed,point,b["y"],base)
        print(seed,arm,"complete",flush=True)
    frame=pd.DataFrame(raw)
    frame.to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(root,definition=digest(definition),fit=fit_stamps,updates=len(draw)*len(ARMS),
         new_native_denoises=0,new_confirmation_opened=0)


def summarize(seeds):
    q=[]
    for seed in seeds:
        paths=((OUT/str(seed),"physical_leads.csv.gz",ARMS),
               (HISTORY/str(seed),"physical_leads.csv.gz",(REFS[HISTORY_NATIVE],)),
               (CAUSAL/str(seed),"causal_direct_physical.csv.gz",(REFS[NATIVE_HISTORY],)))
        for folder,name,arms in paths:
            trusted(folder,name)
            z=pd.read_csv(folder/name,low_memory=False)
            q.append(z[z.arm.isin(arms)])
    raw=pd.concat(q,ignore_index=True)
    assert raw.groupby(["seed","checkpoint","arm","input_sha256"]).lead.nunique().eq(20).all()
    dims=["domain","panel","checkpoint","seed","arm","file"]
    by=points(raw).assign(seed=lambda z:z.seed.astype(str)).groupby(dims)[METRICS].mean().reset_index()
    table=pd.concat((by,by.assign(seed="mean_seed").groupby(dims)[METRICS].mean().reset_index()),ignore_index=True)
    table.to_csv(OUT/"files.csv.gz",index=False,compression=GZIP)
    from score_phase import pairs
    rng,out,exact=np.random.default_rng(81230),[],{}
    for (d,p,ck,seed), group in table.groupby(dims[:4]):
        x=group.set_index(["arm","file"])
        for a,b in ((HISTORY_NATIVE,REFS[HISTORY_NATIVE]),(REFS[NATIVE_HISTORY],NATIVE_HISTORY)):
            u,v=(x.xs(k,level="arm") for k in (a,b))
            assert u.index.equals(v.index)
            np.testing.assert_allclose(u["first"],v["first"],rtol=2e-6,atol=1e-10)
            for m in METRICS:
                q=pairs(u,v,m,rng)
                if q and d!="source" and m=="mse" and ck==480 and seed=="mean_seed":
                    n=len(u)
                    if n not in exact:
                        exact[n]=draws(n)
                    lo,hi=interval(u[m].to_numpy(),v[m].to_numpy(),*exact[n])
                    q.update(group_lo=lo,group_hi=hi)
                if q:
                    out.append(dict(domain=d,panel=p,checkpoint=ck,seed=seed,with_native=a,without_native=b,metric=m,**q))
    result=pd.DataFrame(out)
    result.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=digest(Path(__file__)),seeds=seeds,matched_first_forecast=True,
         new_native_denoises=0,new_confirmation_opened=0)
    print(result.query('domain!="source" and checkpoint==480 and seed=="mean_seed" and metric in ["mse","dynamic","lag1"]')[
         ["panel","with_native","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",type=int,choices=SEEDS,nargs="+",default=list(SEEDS))
    a=cli.parse_args()
    setup()
    OUT.mkdir(exist_ok=True)
    banks=data()
    for seed in a.seeds:
        run(seed,*banks)
    summarize(a.seeds)
