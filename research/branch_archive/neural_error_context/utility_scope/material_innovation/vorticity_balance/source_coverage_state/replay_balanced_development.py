"""Replay the previously opened development panels with all frozen balanced-loss arms."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from clean_direct import load
from coverage_data import Banks
from episode_data import Support
import fit_coverage as core
from fit_balanced_replication import CONFIGS,OUT as FIT,ROOT,SEEDS
from fit_isolated_first import IsolatedState
from issue_balanced_replication import Context,UNIT,device,endpoint
from prepare_coverage import CAD,fingerprints,load_raw
from run_innovations import read_json
from score_external import GZIP,METRICS
from train_prefix import configure

SCOPE=CAD.parent
sys.path.insert(0,str(SCOPE/"differential_residual"))
from replay_development import packets,Native,restored

OUT=ROOT/"replication_development"
ROLES=("valid","meshgraphnets","ntnu")
REFERENCES=("native","simple_refit","strong_direct","ordinary_logit","ordinary_ridge","prior_final","fixed_H","empirical","fforma6")
LABELS={"native":"Native DiPred","simple_refit":"SimpleRes","ordinary_logit":"Frozen logit","prior_final":"Frozen full-input point",
        "prior_balanced":"Full input + balanced loss","prior_plain":"Full input + ordinary loss","history_balanced":"Strict history + balanced loss"}
MAINS=[("prior_balanced",r) for r in (*REFERENCES,"prior_plain","prior_history_query","history_balanced")]
MAINS+=[("history_balanced",r) for r in ("fixed_H","history_plain","ordinary_logit")]


def registered(role,context,native,simple):
    if role=="valid":
        bank,note,_=load_raw(role)
        names=note["refs"]
        for i in range(0,len(bank["meta"]),8):
            s=slice(i,i+8)
            r=[dict(v) for v in bank["meta"][s]]
            cached={a:bank["refs"][s,names.index(a)] for a in REFERENCES}
            yield bank["x"][s],bank["y"][s],r,cached
        return
    for values,rows in packets(role):
        x,b,v=[values[k].cuda().contiguous() for k in ("x","b","v")]
        _,bench=context(x,b,v)
        bench["simple_refit"]=b+UNIT*simple.encoder((x-native.mean)/native.std,(b-native.mean)/native.std)
        yield values["x"],values["y"],rows,{a:bench[a].cpu() for a in REFERENCES}


def frozen():
    weight_files={f"{seed}/{arm}":endpoint(arm,seed) for seed in SEEDS for arm in CONFIGS}
    models={}
    for k,p in weight_files.items():
        model=IsolatedState().cuda().eval().requires_grad_(False)
        model.load_state_dict(torch.load(p,map_location="cuda",weights_only=True))
        models[k]=model
    return models,{k:sha_file(f) for k,f in weight_files.items()}


def file_merge(q):
    keys=["role","domain","cluster","file","seed","arm"]
    return q.groupby(keys)[list(METRICS)].mean().reset_index()


def paired(q):
    records=[]
    for (role,domain),files in q.groupby(["role","domain"]):
        learned=files[files.seed.gt(0)]
        refs=files[files.seed.eq(0)]
        avg=learned.groupby(["cluster","file","arm"],as_index=False)[list(METRICS)].mean()
        sets={str(s):learned[learned.seed.eq(s)] for s in SEEDS}
        sets["three_seed"]=avg
        for seed,frame in sets.items():
            whole=pd.concat([frame,refs],ignore_index=True)
            for metric in METRICS:
                cube=whole.groupby(["cluster","arm"])[metric].mean().unstack("arm")
                draws=np.random.default_rng(277).integers(0,len(cube),size=(2400,len(cube)))
                for a,b in MAINS:
                    both=cube[[a,b]].to_numpy()
                    m=both.mean(0)
                    assert np.isfinite(both).all() and m[1]>0
                    e=both[draws].mean(axis=1)
                    delta=100*(1-e[:,0]/e[:,1])
                    records.append(dict(role=role,domain=domain,seed=seed,metric=metric,arm=a,reference=b,
                                        files=whole.file.nunique(),clusters=len(cube),candidate=m[0],baseline=m[1],
                                        effect_pct=100*(1-m[0]/m[1]),file_lo=np.quantile(delta,.025),file_hi=np.quantile(delta,.975)))
    return pd.DataFrame(records)


@torch.inference_mode()
def main():
    configure()
    device()
    OUT.mkdir(exist_ok=True)
    models,hashes=frozen()
    reg={r:sha_file(SCOPE/"cohorts/ntnu"/f"{r}_cache.json") for r in ROLES if r!="valid"}
    reg["valid"]=sha_file(CAD/"valid_identity.json")
    spec=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"DEVELOPMENT_REPLAY.md"),weights=hashes,archives=reg,
              original_coverage=sha_file(ROOT/"coverage_source.json"),new_native_denoises=0,data_previously_used=True)
    lock=OUT/"definition.json"
    if lock.exists():
        assert read_json(lock)==spec
    else:
        write(lock,spec)
    source= Banks()
    excluded={}
    for table,values,_ in source.panels.values():
        for k,v in fingerprints(table.to_dict("records"),values["x"],values["y"]).items():
            assert k not in excluded
            excluded[k]=v
    del source
    helper=Support()
    context=Context()
    native=Native()
    simple=restored("simple_fit",42)
    history=load(core.PURE)
    records=[]
    lineage=[]
    for role in ROLES:
        for x,y,rows,refs in registered(role,context,native,simple):
            fingerprints_now=fingerprints(rows,x,y)
            keep=[]
            for n,r in enumerate(rows):
                identity=(r["domain"],r["file"])
                overlap=max(len(fingerprints_now[identity]&old) for old in excluded.values())
                accepted=identity not in excluded and overlap<5
                lineage.append(dict(role=role,domain=identity[0],file=identity[1],origin=r["origin"],member=r["member"],
                                    included=accepted,exact_shared_source_fields=overlap,registered_identity_overlap=identity in excluded))
                if accepted:
                    keep.append(n)
            if not keep:
                continue
            rows=[rows[n] for n in keep]
            for r in rows:
                r["case"]=str(r["group"])
                r["actual_dt_s"]=r.get("dt",float("nan"))
                r["source_equivalent_dt_s"]=r["actual_dt_s"]
                r["cluster"]=str(r["group"]) if role=="ntnu" else r["file"]
            x=x[keep].cuda().contiguous()
            y=y[keep]
            refs={k:v[keep] for k,v in refs.items()}
            clock=torch.ones(len(x),dtype=torch.long,device="cuda")
            proxy=history(x,x[:,:,-1:].expand_as(x),clock)
            meta=SimpleNamespace(rows=rows,target=y,mask=torch.ones_like(y[:,0],dtype=torch.bool))
            for label,p in refs.items():
                records.extend(dict(v,role=role,cluster=rows[j//20]["cluster"]) for j,v in enumerate(core.records(meta,p,"reference",label,640,0)))
            groups={}
            for arm,(anchor,native_query,weighted) in CONFIGS.items():
                key=(anchor,native_query)
                center=refs[anchor].cuda()
                if key not in groups:
                    b=refs["native"].cuda() if native_query=="native" else proxy
                    groups[key]=core.model_input(x,center,proxy,b,clock,helper)
                for seed in SEEDS:
                    yhat=(center+models[f"{seed}/{arm}"](*groups[key],"parallel")[0]).cpu()
                    records.extend(dict(v,role=role,cluster=rows[j//20]["cluster"]) for j,v in enumerate(core.records(meta,yhat,"broad",arm,640,seed)))
        print(role,"scored",flush=True)
    pd.DataFrame(lineage).to_csv(OUT/"lineage.csv",index=False)
    q=pd.DataFrame(records)
    key=["role","domain","file","origin","member","seed","arm","lead"]
    assert not q.duplicated(key).any()
    q=q.assign(first=q.mse.where(q.lead.eq(1)),early5=q.mse.where(q.lead.le(5)),late5=q.mse.where(q.lead.ge(16)))
    q.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    file=file_merge(q)
    file.to_csv(OUT/"file_scores.csv",index=False)
    out=paired(file)
    out.to_csv(OUT/"paired.csv",index=False)
    plots=OUT/"figures"
    plots.mkdir(exist_ok=True)
    data=[]
    for (role,domain),t in q[q.arm.isin(LABELS)].groupby(["role","domain"]):
        s=t.groupby(["file","lead","arm"]).mse.mean().groupby(level=[1,2]).mean().unstack()
        assert s.index.tolist()==list(range(1,21)) and set(s)==set(LABELS)
        render(s,LABELS,plots/f"{role}_{domain}")
        data.append(s.assign(role=role,domain=domain).reset_index())
    pd.concat(data,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    assert all(Image.open(x).size==(1500,600) for x in plots.glob("*.png"))
    write(OUT/"receipt.json",dict(locked=sha_file(lock),new_native_denoises=0,rows=len(q),no_weight_selection=True,
          products={str(p.relative_to(OUT)):sha_file(p) for p in OUT.rglob("*") if p.is_file() and p.name!="receipt.json"}))
    print(out.query("seed=='three_seed' & metric=='mse' & arm=='prior_balanced'")[
          ["domain","reference","effect_pct","file_lo","file_hi","files","clusters"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
