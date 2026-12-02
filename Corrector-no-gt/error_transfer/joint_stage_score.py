"""Pair residual and temporal-change scores from the single-draw stage study."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, sha
from .joint_stage_readout import ARMS, LAG, R, TAG, WIDTHS, Bank, build, delta, paths
from .joint_stage_trajectory import LABELS, paths as stage_files
from .parent_error_state import SEEDS, STEPS

KEYS=["condition","file","origin","t"]
VALUES=["baseline","baseline_wave","baseline_change","gain","gain_wave","gain_change"]
PERIODS=((21,40),(21,200),(161,200))


def paired(wanted):
    report=[]
    weights={}
    pairs=[]
    for width in wanted:
        for seed in SEEDS:
            for role in ("fit","dev"):
                frames={}
                records={}
                for arm in ARMS:
                    p=R/f"{TAG}_{seed}_w{width}_{arm}_{role}.csv.gz"
                    t=pd.read_csv(p)
                    assert len(t)==(216 if role=="dev" else 1656)
                    assert len(t.groupby(KEYS))==len(t)
                    assert t[VALUES].notna().all().all()
                    selected,saved,_=paths(seed,width,arm)
                    c=torch.load(saved,map_location="cpu")
                    weights[seed,width,arm]=dict(config=c["config"],step=c["step"],training_seconds=c["seconds"],
                                                 sha256=sha(selected),checkpoint_bytes=selected.stat().st_size)
                    records[arm]=c["config"]
                    assert c["step"]==STEPS and c["optimizer"]["state"]
                    assert c["config"]["code"]==sha(Path(__file__).with_name("joint_stage_readout.py"))
                    assert t.weight_sha256.unique().tolist()==[weights[seed,width,arm]["sha256"]]
                    frames[arm]=t[KEYS+VALUES]
                assert len({(c["parameters"],c["schedule"],c["batch"]) for c in records.values()})==1
                for control,frame in frames.items():
                    joined=frames["ordered"].merge(frame,on=KEYS,suffixes=("","_ref"),validate="one_to_one")
                    assert len(joined)==len(frame)==len(frames["ordered"])
                    for field in VALUES[:3]:
                        assert np.array_equal(joined[field],joined[field+"_ref"])
                    for lo,hi in PERIODS:
                        chunk=joined[(joined.t>=lo-1)&(joined.t<hi)]
                        files=chunk.groupby(["condition","file"])[VALUES+[k+"_ref" for k in VALUES[3:]]].mean()
                        if (lo,hi)==(21,200):
                            pairs.append(files.assign(seed=seed,width=width,role=role,control=control).reset_index())
                        reg=files.groupby(level=0).mean()
                        for re,v in [("equal_Re",reg.mean()),*reg.iterrows()]:
                            report.append(dict(width=width,seed=seed,role=role,control=control,condition=re,lo=lo,hi=hi,
                                gain_pct=100*v.gain/v.baseline,gain_ref_pct=100*v.gain_ref/v.baseline,
                                over_control_pct=100*(v.gain-v.gain_ref)/(v.baseline-v.gain_ref),
                                within_pp=100*(v.gain_wave-v.gain_wave_ref)/v.baseline,
                                signed_change_gain_pct=100*v.gain_change/v.baseline_change,
                                signed_change_over_control_pct=100*(v.gain_change-v.gain_change_ref)/
                                                                 (v.baseline_change-v.gain_change_ref)))
    table=pd.DataFrame(report)
    table.to_csv(R/f"{TAG}_summary.csv",index=False)
    out=[]
    for (width,role,control),g in pd.concat(pairs).groupby(["width","role","control"]):
        f=g.groupby(["condition","file"])[["baseline","gain","gain_ref","baseline_change","gain_change","gain_change_ref"]].mean()
        rng=np.random.default_rng(8321)
        samples=[]
        for _,q in f.groupby(level=0):
            x=q.to_numpy()
            idx=rng.integers(len(x),size=(10000,len(x)))
            samples.append(x[idx].mean(axis=1))
        b,a,c,bc,ac,cc=np.mean(samples,axis=0).T
        l,h=np.percentile(100*(a-c)/(b-c),(2.5,97.5))
        lc,hc=np.percentile(100*(ac-cc)/(bc-cc),(2.5,97.5))
        mean=f.groupby(level=0).mean().mean()
        out.append(dict(width=width,role=role,control=control,
            gain_pct=100*(mean.gain-mean.gain_ref)/(mean.baseline-mean.gain_ref),p025=l,p975=h,
            signed_change_pct=100*(mean.gain_change-mean.gain_change_ref)/(mean.baseline_change-mean.gain_change_ref),
            change_p025=lc,change_p975=hc,files=len(f),better=int((f.gain>f.gain_ref).sum())))
    table=pd.DataFrame(out)
    table.to_csv(R/f"{TAG}_paired.csv",index=False)
    (R/f"{TAG}_weights.json").write_text(json.dumps(list(weights.values()),indent=2)+"\n")
    print(table.query('control!="ordered"').round(5).to_string(index=False),flush=True)


def audit(wanted):
    std=torch.load(CHECKPOINT,map_location="cpu")["normalization"]["std"].cuda()
    rows=[]
    for seed in SEEDS:
        bank=Bank(seed,"dev",std)
        for role in ("fit","dev"):
            cache,meta=stage_files(seed,role)
            note=json.loads(meta.read_text())
            assert note["sha256"]==sha(cache) and note["config"]["labels"]==list(LABELS)
            assert note["sample_calls"]==len(note["config"]["cases"])*len(LABELS)*10
            assert note["final_velocity_max_difference"]<1e-6
        x,e,_,_,d=bank.batch(torch.arange(1,device="cuda"),1,"ordered")
        sh=bank.batch(torch.arange(1,device="cuda"),1,"shuffled")[0]
        f=bank.batch(torch.arange(1,device="cuda"),1,"final")[0]
        assert torch.equal(x[:,:6],sh[:,:6]) and torch.equal(x[:,:6],f[:,:6])
        assert not torch.equal(x[:,6:],f[:,6:])
        supported=delta(bank.error.flatten(0,1)).square().mean((1,2,3,4)).unflatten(0,bank.error.shape[:2])
        fraction=float(supported[:,1:].sum()/bank.baseline_diff[:,1:].sum())
        assert 0<fraction<=1.
        for width in wanted:
            file,_,_=paths(seed,width,"ordered")
            c=torch.load(file,map_location="cpu")
            m=build(seed,width)
            m.load_state_dict(c["model"])
            x=x.detach().requires_grad_()
            output=m(x)
            grad,=torch.autograd.grad(delta(output).square().mean(),x)
            assert output.shape==e.shape and grad.isfinite().all()
            stage_grad=float(grad[:,6:].norm())
            assert stage_grad>0
            rows.append(dict(seed=seed,width=width,lag_frames=LAG,change_energy_representable=fraction,
                phase_to_change_gradient=stage_grad,parameters=c["config"]["parameters"],checkpoint_sha256=sha(file)))
    (R/f"{TAG}_audit.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(rows,flush=True)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("pair","audit"))
    p.add_argument("--widths",nargs="+",type=int,default=WIDTHS)
    a=p.parse_args()
    (paired if a.task=="pair" else audit)(a.widths)
