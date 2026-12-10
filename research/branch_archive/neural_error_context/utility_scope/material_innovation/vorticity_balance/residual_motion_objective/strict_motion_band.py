"""End-to-end strict X-only training and deployment for the full-band readout."""

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import pandas as pd
import torch

from build_issue import aux_full, load, short_forecasts
from capacity_target_support import OUT as CAPACITY, restore_wide, wide_features
from episode_data import Support
from fit_cylinder_state import schedule, verify_clock
from history_basis import native_defaults
from issue_capacity_support import StrictHistory
from issue_prefix_adapt import restore as restore_prefix
from kinematics_data import digest
from lead_transition_model import lead_query
from motion_controls import SEEDS
from objective_joint_lead import OUT as POINT
from physical_metrics import rows
from run_innovations import KEYS, read_json, write
from score_joint_lead import paired
from score_prefix import tensor_hash
from train_joint_lead import OUT as UNIFORM
from train_lead_transition import PREVIOUS_STACK
from train_prefix import COMPRESS, configure
from train_spatial_band_motion import BandHead, BandPanel, HERE, OUT as BAND, STEPS, edge_features, fit_arm
from transfer_relative import CACHE, DEST, LOCK, PREVIOUS, PRIOR_CACHE, get

OUT=HERE/"strict_runs"
ARM="strict_full"


class FrozenHistory:
    def __init__(self,seed):
        prefix,_=restore_prefix(seed,())
        self.context=SimpleNamespace(prefix=prefix)
        self.readout=restore_wide(seed,"wide_history",1200)

    def fields(self,x,h,aux,rates,past):
        context,tokens,base,direction=wide_features(self.context,x,None,h,None,aux,rates,past,"wide_history")
        point=self.readout(context,tokens,base,direction)[0]
        current=lead_query(x,point,aux[:,1],context)
        common,alternative,_=edge_features(point,aux[:,1],h,x)
        return torch.cat((current,common,alternative),1),tokens,point,direction


class StrictPanel(BandPanel):
    @torch.no_grad()
    def prepare(self,frozen):
        kept=[]
        for j in range(0,len(self.x),8):
            i=slice(j,j+8)
            kept.append(frozen.fields(self.x[i],self.h[i],self.aux[i],self.rates[i],self.past[i]))
        self.current,self.tokens,self.base,self.history=map(torch.cat,zip(*kept))

    def predict(self,model,arm,i):
        return model(self.current[i],self.tokens[i],self.base[i],self.history[i],"full")


def train(seed):
    configure()
    root=OUT/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    f=FrozenHistory(seed)
    fit,held=[StrictPanel(name,seed) for name in ("fit","source_held")]
    for p in (fit,held):
        p.prepare(f)
        p.target()
    order=schedule(fit.idx,seed,STEPS[-1])
    old=POINT/str(seed)
    stamp=read_json(old/"lock.json")
    earlier=PREVIOUS_STACK/str(seed)/"draws.csv"
    assert digest(earlier)==stamp["draws"]
    assert [i for j in order for i in j.tolist()]==pd.read_csv(earlier).position.tolist()
    norms=read_json(UNIFORM/str(seed)/"lock.json")["scales"]
    def tensor(values):
        return fit.x.new_tensor(fit.idx.rate.map({int(k):v for k,v in values.items()}).to_numpy())
    spec=dict(code=digest(Path(__file__)),protocol=digest(HERE/"STRICT_BAND.md"),
              matched=digest(BAND/str(seed)/"freeze.json"),history=digest(CAPACITY/str(seed)/"freeze.json"),
              draws=digest(earlier),native_used=False,independent_confirmation_opened=0,new_native_denoises=0)
    lock=root/"lock.json"
    if lock.exists():
        assert read_json(lock)==spec
    else:
        write(lock,spec)
    fit_arm(seed,ARM,fit,held,order,tensor(norms),tensor(stamp["source_first"]),root)
    r=root/ARM/"receipt.json"
    full=read_json(BAND/str(seed)/"full/receipt.json")
    assert read_json(r)["parameters"]==full["parameters"]
    write(root/"freeze.json",dict(lock=digest(lock),seed=seed,weights=digest(r),checkpoint=600,
                                  new_native_denoises=0,independent_confirmation_opened=0))


def restore(seed):
    root=OUT/str(seed)
    r=read_json(root/"freeze.json")
    assert digest(root/"lock.json")==r["lock"]
    folder=root/ARM
    assert digest(folder/"receipt.json")==r["weights"]
    w=folder/"step600.pt"
    assert digest(w)==read_json(folder/"receipt.json")["products"][w.name]
    m=BandHead().cuda().eval()
    m.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
    return m


class StrictIssue:
    def __init__(self,seed=42):
        self.source=StrictHistory(seed)
        self.context=FrozenHistory(seed)
        self.model=restore(seed)

    @torch.inference_mode()
    def readout(self,x,h,rate,past=None,aux=None):
        if past is None:
            past=short_forecasts(x,self.source.helper).cuda()
        if aux is None:
            aux=aux_full(x,self.source.helper).cuda()
        q,t,p,d=self.context.fields(x,h,aux,x.new_full((len(x),),rate),past)
        return self.model(q,t,p,d,"full")[0]

    def __call__(self,x,rate):
        if rate not in (1,2) or x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite [B,2,20,32,64] with a registered sampling code")
        with torch.inference_mode(False),torch.enable_grad():
            v=x.clone() if x.is_inference() else x
            h=self.source(v,rate)
        return self.readout(x,h,rate)


def audit(seed):
    issue=StrictIssue(seed)
    a,d=load("registered_replay",past_only=True)
    reports=[]
    for rate,q in d.groupby("rate"):
        for j in q.index[~q.file.duplicated()][:2]:
            i=slice(j,j+1)
            x=a["x"][i].cuda().contiguous()
            h=a["anchors"][seed]["H"][i].cuda()
            y0=issue.readout(x,h,int(rate),a["past_issues"][i].cuda(),a["auxiliary"][i].cuda())
            torch.cuda.synchronize()
            start=perf_counter()
            with torch.inference_mode():
                y1=issue(x,int(rate))
            torch.cuda.synchronize()
            elapsed=1000*(perf_counter()-start)
            err=y0-y1
            rms=err.square().mean().sqrt().item()
            assert issue.source.spatial.engine.steps==[]
            assert rms<.001 and err.abs().max().item()<.006
            reports.append(dict(file=d.file.iloc[j],boundary=d.boundary.iloc[j],rate=rate,
                                rms=rms,max_diff=err.abs().max().item(),lat_ms=elapsed,denoise_calls=0))
    table=pd.DataFrame(reports)
    path=HERE/"online_strict_full.csv"
    table.to_csv(path,index=False)
    write(HERE/"online_strict_full_receipt.json",dict(code=digest(Path(__file__)),csv=digest(path),
          freeze=digest(OUT/str(seed)/"freeze.json"),windows=len(table),native_denoises=0,independent_confirmation_opened=0))
    print(table[["lat_ms","rms"]].median().to_string(),flush=True)


@torch.no_grad()
def extension_existing(seeds):
    a=read_json(DEST/"issued.json")
    assert digest(LOCK)==a["freeze"]
    x=get(CACHE/(a["freeze"][:20]+"-issued.pt"),a["sha256"])
    real=x["x"].cuda()
    i=pd.DataFrame(x["meta"])
    native_defaults()
    helper=Support()
    p=torch.cat([short_forecasts(q.contiguous(),helper) for q in real.split(8)]).cuda()
    aux=torch.cat([aux_full(q.contiguous(),helper) for q in real.split(8)]).cuda()
    rates=real.new_tensor(i.rate.to_numpy())
    report={}
    for seed in seeds:
        m,f=restore(seed),FrozenHistory(seed)
        h=x["prediction"][str(seed)]["strict_history"].cuda()
        values=[]
        for j in range(0,len(i),8):
            s=slice(j,j+8)
            fields=f.fields(real[s],h[s],aux[s],rates[s],p[s])
            values.append(m(*fields,"full")[0])
        report[seed]=torch.cat(values).cpu()
    seal={str(k):tensor_hash(ARM,v) for k,v in report.items()}
    target=read_json(PREVIOUS/"target.json")
    record=get(PRIOR_CACHE/target["target_path"],target["target_sha256"])
    for key in ("file","rate","origin","boundary","member"):
        assert i[key].tolist()==[r[key] for r in record["rows"]]
    y=record["y"]
    verify_clock(i,dict(x=real.cpu(),y=y))
    return report,i,y,seal


@torch.no_grad()
def score(seeds,extension):
    configure()
    dest=HERE/"strict_results"
    dest.mkdir(exist_ok=True)
    records,identity=[],{}
    base=HERE/"band_results"
    paths=[base]+([HERE/"forcing_extension"] if extension else [])
    references=[]
    for p in paths:
        q=p/"physical_leads.csv.gz"
        assert digest(q)==read_json(p/"receipt.json")["products"][q.name]
        a=pd.read_csv(q)
        references.append(a[a.seed.isin(seeds)&a.arm.isin(("full","full_shift","full_proxy","fit_blend",
                                                           "low_only","free_boundary","wide","wide_history",
                                                           "native","simple_refit","strong_native"))])
    for seed in seeds:
        m,f=restore(seed),FrozenHistory(seed)
        for pane in ("source_held","registered_replay"):
            p=StrictPanel(pane,seed)
            p.prepare(f)
            u=p.issue(m,ARM)
            identity[f"{seed}/{pane}"]=tensor_hash(ARM,u)
            p.target()
            records.extend(dict(r,seed=seed) for r in rows(p.meta,ARM,u,p.truth,p.base))
    if extension:
        values,index,truth,check=extension_existing(seeds)
        meta=index[list(KEYS)].to_dict("records")
        for seed,point in values.items():
            identity[f"{seed}/forcing_extension"]=check[str(seed)]
            records.extend(dict(r,seed=seed,panel="forcing_extension") for r in rows(meta,ARM,point,truth,point))
    data=pd.concat([pd.DataFrame(records),*references],ignore_index=True)
    info=data.groupby([*KEYS,"arm","seed"]).lead
    assert info.size().eq(20).all() and info.nunique().eq(20).all()
    raw=dest/"physical_leads.csv.gz"
    data.to_csv(raw,index=False,compression=COMPRESS)
    t=data.assign(first=data.mse.where(data.lead.eq(1)),early5=data.mse.where(data.lead.le(5)),
                  late5=data.mse.where(data.lead.ge(16)))
    q=paired(t,("full",ARM))
    output=dest/"paired.csv"
    q.to_csv(output,index=False)
    write(dest/"receipt.json",dict(code=digest(Path(__file__)),source={p.name:digest(p/"receipt.json") for p in paths},
          weights={str(s):digest(OUT/str(s)/"freeze.json") for s in seeds},issue_sha256=identity,
          raw=digest(raw),paired=digest(output),physical_leads=len(data),new_native_denoises=0,independent_confirmation_opened=0))
    x=q[q.arm.eq("full")&q.reference.eq(ARM)&q.rate.eq("all")&q.seed.eq(0)]
    print(x[["panel","scope","metric","effect_pct","file_lo","file_hi"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=list(SEEDS))
    p.add_argument("--score",action="store_true")
    p.add_argument("--extension",action="store_true")
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    if a.audit:
        configure()
        audit(a.seeds[0])
    elif a.score:
        score(a.seeds,a.extension)
    else:
        for seed in a.seeds:
            train(seed)
