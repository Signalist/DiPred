"""Check aligned support, model pairing and field-score replay without future inputs."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import save, trusted
from innovation_packets import numeric_inputs
from score_innovation_assay import files
from stage_refinement_fields import filestamp

from field_data import development
from run_context import ARMS, COVERAGE, HERE, OUT, READERS, STEPS, TENDENCY
from train_full_field import OUT as OLDFIELD


def receipt(path):
    r=json.loads(path.read_text())
    assert r["new_native_denoises"]==r["new_confirmation_opened"]==0
    for f,expected in r["products"].items():
        assert filestamp(path.parent/f)==expected
    return r


def certify():
    d=receipt(OUT/"receipt.json")
    assert d["protocol"]==filestamp(HERE/"PROTOCOL.md") and d["code"]==filestamp(HERE/"run_context.py")
    assert d["support_code"]==filestamp(HERE/"clock_support.py")
    assert d["pairing"]["current_pairs"]==26 and d["pairing"]["older_pairs"]==112
    assert d["real_causal_tap_check_passed"]
    files_=sorted(p for p in OUT.glob("*/leads.csv.gz") if p.parent.name.isdigit())
    heads=0
    for p in files_:
        job=p.parent
        r=receipt(job/"receipt.json")
        g=r["held_group"]
        assert r["coverage"]==filestamp(COVERAGE/str(g)/"receipt.json")
        assert r["slots"]==filestamp(COVERAGE/str(g)/"slots_mixed.csv")
        assert r["mean_reference"]==filestamp(TENDENCY/str(g)/"receipt.json")
        assert r["held_group_excluded"]
        train=trusted(COVERAGE/str(g),"training_rows.csv")
        assert all(np.isfinite(r["raw_rms_multiplier"])) and all(a>0 for a in r["raw_rms_multiplier"])
        for reader in READERS:
            for arm in ARMS:
                fold=job/f"{reader}_{arm}"
                fit=receipt(fold/"receipt.json")
                assert fit["trainable_parameters"]==23080 and fit["fold_scale"]==train["fold_scale"]
                log=pd.read_csv(fold/"train.csv")
                assert log["update"].tolist()==list(range(1,385)) and np.isfinite(log.to_numpy()).all()
                assert log.loc[0,"energy"]==0. and log.loc[1,["encoder_gradient","cell_gradient","decoder_gradient"]].min()>0
                for step in STEPS:
                    trusted(fold,f"step{step}.pt")
                heads+=1
        f=pd.read_csv(p)
        assert len(f)==r["held_windows"]*20*len(STEPS)*7
        ids=["file","group","boundary","origin","rate","arm","checkpoint"]
        assert not f.duplicated(ids+["lead"]).any()
        assert f.groupby(ids).lead.nunique().eq(20).all()
    assert len(files_)==7 and heads==42
    return heads


def standalone(q):
    raw,rows,_=numeric_inputs()
    tag,p=next(development(Support()))
    assert tag=="strong"
    select=slice(1,2)
    sample=rows.iloc[1]
    old=raw["predictions"]
    packet=dict(observed=raw["x"][select],native=old["native"][select],history=old["spatial_history"][select],
                anchor=p["center"][select].cpu(),rate=torch.as_tensor(rows.rate.to_numpy()[select]))
    cases={}
    for reader,mode in (("direct","observed"),("mean","signed")):
        folder=OUT/str(int(sample.group))
        key=f"{reader}_{mode}"
        w=folder/key/"step384.pt"
        trusted(folder/key,"step384.pt")
        with tempfile.TemporaryDirectory(prefix="dipred-clock-issue-") as tmp:
            source=Path(tmp)/"inputs.pt"
            dest=Path(tmp)/"outputs.pt"
            torch.save(packet,source)
            argv=[sys.executable,str(HERE/"issue_context.py"),str(source),str(w),str(dest),
                  "--reader",reader,"--support",mode,"--field-sha",filestamp(source),
                  "--fold-receipt",str(folder/"receipt.json")]
            subprocess.run(argv,check=True)
            loaded=torch.load(dest,map_location="cpu",weights_only=True)
            assert loaded["added_native_denoises"]==0 and loaded["input_sha"]==filestamp(source)
        assert loaded["weight_sha"]==filestamp(w)
        true=(p["truth"][select].cpu()-loaded["point"]).square().mean((1,3,4)).numpy().reshape(-1)
        selected=q[q.file.eq(sample.file)&q.rate.eq(sample.rate)&q.origin.eq(sample.origin)
                   &q.arm.eq(key)&q.checkpoint.eq(384)].sort_values("lead")
        assert len(selected)==20
        np.testing.assert_allclose(true,selected.mse,rtol=4e-5,atol=2e-8)
        cases[key]=float(np.max(np.abs(true-selected.mse.to_numpy())))
    return cases


def curves(q):
    data=OLDFIELD/"scores"/"42"/"numeric_strong"
    trusted(data,"leads.csv.gz")
    known=pd.read_csv(data/"leads.csv.gz").query('arm in ["native","simple_refit"]')
    arms={"native":("Native DiPred","#777777"),
          "simple_refit":("SimpleRes","#9763b3"),
          "frozen_spatial":("Frozen strong spatial","#232323"),
          "direct_empty":("Direct readout","#dd8200"),
          "mean_empty":("Mean tendency","#32a378"),
          "direct_signed":("Direct + signed context","#0077a8"),
          "mean_signed":("Mean tendency + signed context","#b54268")}
    p=pd.concat((q,known),ignore_index=True)
    k=["checkpoint","rate","lead","arm"]
    x=files(p,k,("mse",)).groupby(level=k).mean().reset_index()
    for arm,name in (("native","native_mse"),("frozen_spatial","anchor_mse")):
        src=x[x.arm.eq(arm)][k[:-1]+["mse"]].rename(columns={"mse":name})
        x=x.merge(src,on=k[:-1],validate="many_to_one")
    x=x.assign(vs_native=100*(1-x.mse/x.native_mse),vs_spatial=100*(1-x.mse/x.anchor_mse))
    f=OUT/"figures"
    f.mkdir(exist_ok=True)
    x.to_csv(f/"curves.csv",index=False)
    for rate,q in x[x.checkpoint.eq(384)].groupby("rate"):
        for y,ylab in (("mse","Physical velocity MSE"),("vs_native","MSE reduction vs Native (%)"),
                       ("vs_spatial","MSE reduction vs frozen spatial (%)")):
            fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
            for key,(label,color) in arms.items():
                if y=="vs_spatial" and key in ("native","simple_refit"):
                    continue
                z=q[q.arm.eq(key)].sort_values("lead")
                assert z.lead.tolist()==list(range(1,21))
                ax.plot(z.lead,z[y],label=label,color=color,lw=1.4,marker="o",ms=2,
                        ls="--" if key=="frozen_spatial" else "-")
            if y=="mse":
                ax.set_yscale("log")
            else:
                ax.axhline(0,color="#777777",lw=.5)
            ax.set(xlabel="Forecast frame",ylabel=ylab,xticks=[1,5,10,15,20],xlim=(.8,20.2))
            ax.grid(axis="y",alpha=.19)
            ax.legend(ncol=2,frameon=False,fontsize=7.5)
            dest=f/f"rate{rate}_{y}.png"
            fig.savefig(dest,dpi=150)
            plt.close(fig)
            with Image.open(dest) as im:
                assert im.size==(1500,600)
    save(f,code=filestamp(__file__),physical_frames=20,images=6,new_native_denoises=0,new_confirmation_opened=0)


def run():
    setup()
    torch.set_num_threads(4)
    heads=certify()
    r=pd.read_csv(OUT/"leads.csv.gz")
    assert len(r)==52*20*len(STEPS)*10 and set(r.seed)=={42}
    keys=["file","group","origin","rate","boundary","arm","checkpoint","seed"]
    assert not r.duplicated(keys+["lead"]).any() and r.groupby(keys).lead.nunique().eq(20).all()
    curves(r)
    v=dict(held_originals=13,held_groups=7,physical_windows=52,archive_pairs=112,current_pairs=26,
           source_optimizer_updates=heads*384,trained_heads=heads,figures=6,seed=42,
           max_standalone_mse_difference=standalone(r),new_native_denoises=0,new_confirmation_opened=0,
           scripts={f:filestamp(HERE/f) for f in ("run_context.py","clock_support.py","issue_context.py","verify_context.py")})
    (HERE/"verification.json").write_text(json.dumps(v,indent=2,sort_keys=True)+"\n")
    print(json.dumps(v,indent=2,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
