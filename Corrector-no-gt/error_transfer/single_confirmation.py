"""Seal single-path weights and replay registered physical records on each policy's own history."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import PROTOCOL, fields
from analog import TEMPLATES
from .calibrated_modes import file as gain_file
from .components import components
from .data import ROOT, groups
from .foil_archive import part
from .foil_receipt import key, local, verify as verify_previous
from .metrics import record
from .paired_results import summarize
from .single_forecast import Forecast
from wake_audit.evaluate import configure

SEAL=ROOT/"results/freeze_single_diffusion.json"
ARCHIVE=ROOT/"results/single_diffusion_archive.json"
COMMON=["corrected","strong","unordered","initial_only","native","flat","previous_plus","initial_mean","prior"]
DETAIL=["early","opposite","energy","mean_only","wave_only","fixed_gain"]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def plan():
    experiments=[
        dict(panel="naca",h=400,seed=42,noise=None,arms=COMMON+DETAIL),
        dict(panel="naca",h=840,seed=42,noise=None,arms=COMMON+["early","opposite","energy","mean_only"]),
        dict(panel="naca",h=400,seed=7,noise=None,arms=["corrected","unordered","strong"]),
        dict(panel="external",h=960,seed=42,noise=None,arms=COMMON+["early","opposite","energy","mean_only"]),
    ]
    for s in (137,761):
        experiments.append(dict(panel="naca",h=200,seed=42,noise=s,arms=["corrected","unordered","strong","flat","native"]))
    return experiments


def seal():
    previous=verify_previous()
    hashes=dict(previous["sha256"])
    paths=[Path(__file__),ARCHIVE,ROOT/"results/freeze_airfoil_posterior.json",ROOT/"results/single_diffusion_calls.json",ROOT/"results/single_development_choice.json",ROOT/"results/single_diffusion_interventions.json",
           ROOT/"weights/airfoil_lagged_modes.pt",ROOT/"weights/gain_bank_dipred.pt",PROTOCOL]
    for name in ("single_diffusion","refinement_response","single_forecast","modal_covariance",
                 "prefix_skill","calibrated_modes","single_cost","single_interventions","single_summary","register_single_records"):
        paths.append(ROOT/f"{name}.py")
    for s in (42,7):
        for m in ("ordered","unordered"):
            p=gain_file(m,"speed_lead",s)
            checkpoint=torch.load(p,map_location="cpu")
            assert checkpoint["epoch"]==2 and checkpoint["train_seed"]==s
            paths.append(p)
    for mode,cal,ep in [("ordered_prior","speed_lead",2),("ordered","fixed",1)]:
        p=gain_file(mode,cal,42)
        assert torch.load(p,map_location="cpu")["epoch"]==ep
        paths.append(p)
    for p in paths:
        hashes[key(p)]=digest(p)
    ext=json.loads(ARCHIVE.read_text())
    original=json.loads(PROTOCOL.read_text())["records"]
    assert not {r["file"] for r in ext["records"]}.intersection(ext["excluded_files"])
    assert len({r["re"] for r in ext["records"]})==len(ext["records"])
    assert not {r["file"] for r in original["test"]}.intersection(r["file"] for role in ("train","development") for r in original[role])
    speed=torch.load(TEMPLATES,map_location="cpu")["speed"].numpy()
    obj=dict(source_speed_terciles=np.quantile(speed,[1/3,2/3]).tolist(),
             speed_subgroups="Source-template vector RMS speed terciles predefined before target velocities. Subgroup effects are descriptive and retain file and Re counts.",
             method="signed projected modal response with four coefficients per channel and direction depending on observed speed and lead",
             primary="corrected",sampling="Default: original sign=0 path. Each sensitivity repeat uses exactly one sign=1 path per release; deterministic seeds hash repeat, filename, prefix origin, physical window. No ensemble.",
             panels=plan(),history="NACA uses assessment records opened in earlier projects; excluded from current training and selection. External names were registered by metadata and exclude the 48 files in the three earlier panels. No claim of new Reynolds groups.",
             original_files=original["test"],external_files=[r["file"] for r in ext["records"]],
             primary_spans=[[21,200],[1,200],[161,200]],units="Average starts within files, files within Re, and then weight Re equally. All stochastic/training repeats are separate.",
             sha256=hashes)
    with SEAL.open("x") as f:
        json.dump(obj,f,indent=2,sort_keys=True);f.write("\n")
    print("sealed",len(hashes),"files",flush=True)


def verify():
    v=json.loads(SEAL.read_text())
    for name,expected in v["sha256"].items():
        if digest(local(name))!=expected:raise ValueError("frozen artifact changed: "+name)
    return v


def label(plan):
    noise="zero" if plan["noise"] is None else f"noise{plan['noise']}"
    return f"singledraw{noise}_{plan['panel']}_{plan['h']}_registered_b42_c42_s{plan['seed']}"


@torch.inference_mode()
def replay(obj,section):
    basis=torch.load(ROOT/"weights/gain_bank_dipred.pt",map_location="cuda")["basis"][:,:2].contiguous()
    archive=json.loads(ARCHIVE.read_text())["records"]
    for exp in obj["panels"]:
        if exp["panel"]!=section:
            continue
        h=exp["h"]
        tag=label(exp)
        items=([dict(r,start=s) for r in obj["original_files"] for s in (0,400) if s+20+h<=r["frames"]]
               if section=="naca" else archive)
        if section=="naca" and h==200:
            # Use exactly the same two releases as the paired 400-frame plan.
            permitted={r["file"] for r in obj["original_files"] if r["frames"]>=820}
            items=[r for r in items if r["start"]==0 or r["file"] in permitted]
        expected={(r["file"],r["start"]) for r in items}
        outdir=ROOT/"results/matched"
        pending=[]
        for arm in exp["arms"]:
            dst=outdir/f"{tag}_{arm}.csv.gz"
            if dst.exists():
                df=pd.read_csv(dst)
                actual=set(zip(df.file,df.origin))
                assert actual==expected and (df.groupby(["file","origin"]).t.nunique()==h//20).all() and len(df)==len(items)*h//20
            else:
                pending.append(arm)
        # All arms receive the exact same original prefix before the score
        # function requests its target. Each arm computes one independent rollout.
        models={arm:Forecast(arm,exp["seed"]) for arm in pending}
        outputs={arm:[] for arm in pending}
        digests=[]
        if pending:
            for batch in groups(items,1 if section=="external" else 4):
                x=part(batch[0],0,20) if section=="external" else fields(batch,0,20)
                issued={}
                released={}
                for arm,model in models.items():
                    if model.gain is not None:
                        issued[arm]={}
                        def observed(t,p,v,g):
                            issued[arm][t]=(p,g)
                        released[arm]=model(x,h,exp["noise"],batch,observe_gain=observed)
                    else:
                        released[arm]=model(x,h,exp["noise"],batch)
                if any(not torch.isfinite(v).all() for v in released.values()):raise FloatingPointError((tag,batch))
                y=part(batch[0],20,h) if section=="external" else fields(batch,20,h)
                speed=x.square().sum(1).mean((1,2,3)).sqrt().tolist()
                for row,a,b in zip(batch,x,y):
                    digests.append(dict(file=row["file"],origin=row["start"],
                                        prefix=hashlib.sha256(a.cpu().contiguous().numpy().tobytes()).hexdigest(),
                                        target=hashlib.sha256(b.cpu().contiguous().numpy().tobytes()).hexdigest()))
                for arm,v in released.items():
                    for t in range(0,h,20):
                        vp,yp=v[:,:,t:t+20],y[:,:,t:t+20]
                        record(outputs[arm],"single_diffusion",exp["seed"],section,arm,batch,t,vp,yp)
                        comp=components(x,yp,vp,basis,y[:,:,t-1] if t else x[:,:,-1],v[:,:,t-1] if t else x[:,:,-1])
                        for row,vals,sp in zip(outputs[arm][-len(batch):],comp,speed):
                            row.update(vals,sample_seed=exp["noise"],prefix_speed=sp)
                        if arm in issued:
                            p,g=issued[arm][t]
                            change=vp-p
                            stats=torch.cat([g.flatten(1),torch.stack([(p-yp).square().mean((1,2,3,4)),
                                (change*(yp-p)).mean((1,2,3,4)),change.square().mean((1,2,3,4))],1)],1).tolist()
                            for row,(du,au,dv,av,base,work,norm) in zip(outputs[arm][-len(batch):],stats):
                                row.update(gain_dc_u=du,gain_wave_u=au,gain_dc_v=dv,gain_wave_v=av,
                                           strong_mse_on_current=base,signed_work=work,increment_energy=norm)
                print(tag,"released and scored",[r["file"] for r in batch],flush=True)
            for arm,records in outputs.items():
                df=pd.DataFrame(records)
                assert len(df)==len(items)*h//20
                path=outdir/f"{tag}_{arm}.csv.gz"
                temp=outdir/f".{tag}_{arm}.part.gz"
                df.to_csv(temp,index=False);temp.replace(path)
            (ROOT/"results"/f"{tag}_digests.json").write_text(json.dumps(digests,indent=2)+"\n")
        noise="zero" if exp["noise"] is None else f"noise{exp['noise']}"
        summarize("singledraw"+noise,section,h,"registered",exp["seed"],42,42,"corrected")
        print("verified",tag,len(items),len(exp["arms"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=["seal","verify","naca","external"])
    a=parser.parse_args()
    configure("cuda")
    if a.task=="seal":seal()
    elif a.task=="verify":print("verified",len(verify()["sha256"]),"sealed artifacts")
    else:replay(verify(),a.task)
