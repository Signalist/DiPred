"""Apply fixed consolidated models to the previously used forcing extension."""

from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import render
from build_issue import aux_full, short_forecasts
from capacity_target_support import ARMS, OUT, restore_wide, wide_features
from episode_data import Support
from fit_cylinder_state import verify_clock
from history_basis import native_defaults
from issue_target_support import restore
from kinematics_data import digest
from motion_controls import SEEDS
from physical_metrics import rows
from run_innovations import KEYS, read_json, write
from sampling_context.score_context import METRICS, boot, gain
from score_innovations import shared_clock
from score_prefix import tensor_hash
from train_prefix import COMPRESS, configure
from train_target_support import HERE, FrozenForecast
from transfer_relative import CACHE, DEST, LOCK, PREVIOUS, PRIOR_CACHE, get

OUT_DIR=HERE/"forcing_extension"


def freeze():
    OUT_DIR.mkdir(exist_ok=True)
    input_receipt=read_json(DEST/"issued.json")
    assert input_receipt["freeze"]==digest(LOCK)
    proof=dict(code=digest(Path(__file__)),prior_issue=digest(DEST/"issued.json"),
               target_identity=digest(PREVIOUS/"target.json"),fixed_checkpoint=1200,
               modes=list(ARMS),seeds=list(SEEDS),cutoff="all available registered 1-20 leads",
               previous_use=True,weights={str(s):digest(OUT/str(s)/"freeze.json") for s in SEEDS},
               independent_confirmation_opened=0,new_native_denoises=0)
    lock=OUT_DIR/"freeze.json"
    if lock.exists():
        assert read_json(lock)==proof
    else:
        write(lock,proof)
    return input_receipt


@torch.no_grad()
def issue(pins):
    archive=get(CACHE/(pins["freeze"][:20]+"-issued.pt"),pins["sha256"])
    native_defaults()
    helper=Support()
    x=archive["x"].cuda()
    index=pd.DataFrame(archive["meta"])
    assert index.file.nunique()==13 and len(index)==52
    rate=x.new_tensor(index.rate.to_numpy())
    support=torch.cat([short_forecasts(z.contiguous(),helper) for z in x.split(8)]).cuda()
    aux=torch.cat([aux_full(z.contiguous(),helper) for z in x.split(8)]).cuda()
    forecasts={}
    for seed in SEEDS:
        bases=archive["prediction"][str(seed)]
        a,h,b=[bases[k].cuda() for k in ("strong_native","strict_history","native")]
        f=FrozenForecast(seed)
        stacked=restore(seed,("raw",))["raw"]
        models={k:restore_wide(seed,k,1200) for k in ARMS}
        draw={k:[] for k in ("incumbent","stacked",*ARMS)}
        for i in range(0,len(x),8):
            s=slice(i,i+8)
            q,o,base,d,state=f.from_issued(x[s],a[s],h[s],b[s],rate[s],support[s],("raw",))
            draw["incumbent"].append(base)
            draw["stacked"].append(stacked(q,torch.cat((o,state["raw"]),2),base,d)[0])
            for arm,m in models.items():
                paired_a,paired_b=(None,None) if arm=="wide_history" else (a[s],b[s])
                info=wide_features(f,x[s],paired_a,h[s],paired_b,aux[s],rate[s],support[s],arm)
                draw[arm].append(m(*info)[0])
        for k in draw:
            draw[k]=torch.cat(draw[k]).cpu()
        for k in ("native","simple_refit","strong_native","strict_history","fit_blend","free_convex","span_observed"):
            draw[k]=bases[k]
        forecasts[seed]=draw
    write(OUT_DIR/"issued.json",dict(freeze=digest(OUT_DIR/"freeze.json"),windows=len(index),files=int(index.file.nunique()),
          forecasts={str(s):{k:tensor_hash(k,v) for k,v in f.items()} for s,f in forecasts.items()},
          new_native_denoises=0,independent_confirmation_opened=0))
    return forecasts,index,x.cpu()


def compare(t):
    data=[]
    for scope,q in (("whole",t),("common_clock",shared_clock(t))):
        for rate,v in [("all",q),*((str(k),f) for k,f in q.groupby("rate"))]:
            for seed,F in [(0,v),*v.groupby("seed")]:
                metrics=METRICS if scope=="whole" else ("mse",)
                frame=F.groupby(["group","file","arm"])[list(metrics)].mean()
                for metric in metrics:
                    w=frame[metric].unstack("arm")
                    for a in ARMS:
                        for b in w:
                            if a==b:
                                continue
                            pair=w[[a,b]].dropna()
                            out=boot(pair,gain)
                            if out:
                                data.append(dict(scope=scope,rate=rate,seed=seed,metric=metric,arm=a,reference=b,**out))
    return pd.DataFrame(data)


@torch.no_grad()
def score(forecasts,index,x):
    receipt=read_json(PREVIOUS/"target.json")
    data=get(PRIOR_CACHE/receipt["target_path"],receipt["target_sha256"])
    for k in ("file","rate","origin","boundary","member"):
        assert index[k].tolist()==[r[k] for r in data["rows"]]
    y=data["y"]
    verify_clock(index,dict(x=x,y=y))
    meta=index[list(KEYS)].to_dict("records")
    raw=pd.DataFrame([dict(r,seed=s) for s,methods in forecasts.items() for arm,p in methods.items()
                       for r in rows(meta,arm,p,y,methods["incumbent"])])
    assert raw.groupby([*KEYS,"arm","seed"]).lead.nunique().eq(20).all()
    raw.to_csv(OUT_DIR/"physical_leads.csv.gz",index=False,compression=COMPRESS)
    complete=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                        late5=raw.mse.where(raw.lead.ge(16)))
    pairs=compare(complete)
    pairs.to_csv(OUT_DIR/"paired.csv",index=False)
    curves=raw.groupby(["rate","file","arm","lead"]).mse.mean().groupby(level=["rate","arm","lead"]).mean().reset_index()
    curves.to_csv(OUT_DIR/"curves.csv",index=False)
    labels=dict(native="Native",simple_refit="SimpleRes",strong_native="Strong Native-aware",
                incumbent="Frozen incumbent",stacked="Staged control",wide_native="Wide Native-aware",
                wide_proxy="Wide, history query",wide_history="Wide, X-only")
    for rate,p in curves.groupby("rate"):
        render(p.pivot(index="lead",columns="arm",values="mse"),labels,OUT_DIR/f"rate{rate}")
    files=("physical_leads.csv.gz","paired.csv","curves.csv",*(p.name for p in sorted(OUT_DIR.glob("*.png"))))
    write(OUT_DIR/"receipt.json",dict(code=digest(Path(__file__)),issued=digest(OUT_DIR/"issued.json"),
          frozen=digest(OUT_DIR/"freeze.json"),target=digest(PREVIOUS/"target.json"),same_facility_previously_used=True,
          products={k:digest(OUT_DIR/k) for k in files},physical_leads=len(raw),new_native_denoises=0,
          independent_confirmation_opened=0))
    t=pairs[pairs.rate.eq("all")&pairs.scope.eq("whole")&pairs.seed.eq(0)&pairs.metric.eq("mse")&
            pairs.arm.eq("wide_native")]
    print(t[["arm","reference","effect_pct","file_lo","file_hi"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    configure()
    score(*issue(freeze()))
