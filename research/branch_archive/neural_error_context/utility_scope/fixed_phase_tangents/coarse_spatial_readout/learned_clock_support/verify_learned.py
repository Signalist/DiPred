"""Check disjoint auxiliary training and regenerate physical 20-lead plots."""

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
from run_learned import ALIGNED, ARMS, COVERAGE, HERE, OUT, STEPS
from train_full_field import OUT as BASELINES


def check(path):
    r=json.loads(path.read_text())
    assert r["new_native_denoises"]==r["new_confirmation_opened"]==0
    for f,value in r["products"].items():
        assert filestamp(path.parent/f)==value
    return r


def receipts():
    top=check(OUT/"receipt.json")
    assert top["code"]==filestamp(HERE/"run_learned.py")
    assert top["auxiliary_code"]==filestamp(HERE/"auxiliary.py")
    assert top["protocol"]==filestamp(HERE/"PROTOCOL.md")
    assert top["matched_aligned_context"]==filestamp(ALIGNED/"receipt.json")
    counts=dict(auxiliary=0,reader=0)
    dirs=sorted(j for j in OUT.iterdir() if j.is_dir() and j.name.isdigit())
    for job in dirs:
        t=check(job/"receipt.json")
        g=t["held_group"]
        r=check(COVERAGE/str(g)/"receipt.json")
        assert t["reference"]==filestamp(COVERAGE/str(g)/"receipt.json")
        assert t["slots"]==filestamp(COVERAGE/str(g)/"slots_mixed.csv")
        assert t["aux_inputs_strict_prefix"]
        all_=set(r["current_groups"])|set(r["old_groups"])
        used={}
        for member in ("inner0","inner1","outer_issuance"):
            anchor=job/"auxiliary"/member
            m=check(anchor/"receipt.json")
            assert m["source_only_observed_targets"] and g not in m["groups"]
            log=pd.read_csv(anchor/"train.csv")
            assert log["update"].tolist()==list(range(1,129))
            assert np.isfinite(log.to_numpy()).all() and log.loc[1,"gradient"]>0
            used[member]=set(m["groups"])
            counts["auxiliary"]+=128
        assert used["outer_issuance"]==all_==used["inner0"]|used["inner1"]
        assert not used["inner0"]&used["inner1"]
        for a in ARMS:
            m=check(job/a/"receipt.json")
            assert m["fold_scale"]==r["fold_scale"] and m["trainable_parameters"]==23080
            f=pd.read_csv(job/a/"train.csv")
            assert f["update"].tolist()==list(range(1,385)) and np.isfinite(f.to_numpy()).all()
            assert f.loc[0,"energy"]==0 and f.loc[1,["encoder_gradient","cell_gradient","decoder_gradient"]].min()>0
            counts["reader"]+=384
        match=pd.read_csv(job/"observed_auxiliary.csv")
        assert len(match)==t["held_windows"]*2*4*3
        expected=["file","group","boundary","origin","rate","cut","offset","arm"]
        assert not match.duplicated(expected).any() and set(match.arm)=={"learned","fforma","persistence"}
    assert len(dirs)==7 and counts=={"auxiliary":2688,"reader":5376}
    return counts


def issue_check(p):
    raw,m,_=numeric_inputs()
    key,ready=next(development(Support()))
    assert key=="strong"
    i=slice(1,2)
    r=m.iloc[1]
    z=raw["predictions"]
    data=dict(observed=raw["x"][i],native=z["native"][i],history=z["spatial_history"][i],
              anchor=ready["center"][i].cpu(),rate=torch.as_tensor(m.rate.to_numpy()[i]))
    w=OUT/str(int(r.group))
    with tempfile.TemporaryDirectory(prefix="dipred-learned-clock-") as dest:
        in_=Path(dest)/"past_and_b.pt"
        out_=Path(dest)/"output.pt"
        torch.save(data,in_)
        argv=[sys.executable,str(HERE/"issue_learned.py"),str(in_),str(w/"auxiliary"/"outer_issuance"/"weights.pt"),
              str(w/"learned_signed"/"step384.pt"),str(out_),"--field-sha",filestamp(in_)]
        subprocess.run(argv,check=True)
        actual=torch.load(out_,map_location="cpu",weights_only=True)
    assert actual["added_native_denoises"]==0
    risk=(ready["truth"][i].cpu()-actual["point"]).square().mean((1,3,4)).reshape(-1).numpy()
    q=p[p.arm.eq("learned_signed")&p.checkpoint.eq(384)&p.file.eq(r.file)&p.origin.eq(r.origin)&p.rate.eq(r.rate)].sort_values("lead")
    assert q.lead.tolist()==list(range(1,21))
    np.testing.assert_allclose(risk,q.mse,rtol=4e-5,atol=2e-8)
    return float(np.max(np.abs(risk-q.mse.to_numpy())))


def figures(data):
    prior=BASELINES/"scores"/"42"/"numeric_strong"
    trusted(prior,"leads.csv.gz")
    other=pd.read_csv(prior/"leads.csv.gz").query('arm in ["native","simple_refit"]')
    p=pd.concat((data,other),ignore_index=True)
    k=["checkpoint","rate","lead","arm"]
    r=files(p,k,("mse",)).groupby(level=k).mean().reset_index()
    v=r[r.arm.eq("native")][k[:-1]+["mse"]].rename(columns={"mse":"native"})
    r=r.merge(v,on=k[:-1],validate="many_to_one").assign(gain_pct=lambda x:100*(1-x.mse/x.native))
    dest=OUT/"figures"
    dest.mkdir(exist_ok=True)
    r.to_csv(dest/"curves.csv",index=False)
    styles={"native":("Native DiPred","#888888"),"simple_refit":("SimpleRes","#9e64aa"),
            "frozen_spatial":("Frozen strong spatial","#262626"),"mean_empty":("Mean tendency","#d98600"),
            "former_clock_signed":("FFORMA context","#32a178"),
            "learned_signed":("Learned short-forecast context","#0074ab")}
    for rate,v in r[r.checkpoint.eq(384)].groupby("rate"):
        for name,label in (("mse","Physical velocity MSE"),("gain_pct","MSE reduction vs Native (%)")):
            fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
            for key,(text,color) in styles.items():
                q=v[v.arm.eq(key)].sort_values("lead")
                assert q.lead.tolist()==list(range(1,21))
                ax.plot(q.lead,q[name],label=text,color=color,lw=1.5,marker="o",ms=2)
            if name=="mse":
                ax.set_yscale("log")
            else:
                ax.axhline(0,color="#888888",lw=.5)
            ax.set(xlabel="Forecast frame",ylabel=label,xticks=[1,5,10,15,20],xlim=(.8,20.2))
            ax.grid(axis="y",alpha=.22)
            ax.legend(ncol=2,fontsize=8,frameon=False)
            f=dest/f"rate{rate}_{name}.png"
            fig.savefig(f,dpi=150)
            plt.close(fig)
            with Image.open(f) as im:
                assert im.size==(1500,600)
    save(dest,code=filestamp(__file__),figures=4,frames=20,new_native_denoises=0,new_confirmation_opened=0)


def run():
    setup()
    torch.set_num_threads(4)
    counts=receipts()
    p=pd.read_csv(OUT/"leads.csv.gz")
    assert len(p)==52*20*len(STEPS)*5
    figures(p)
    summary=dict(held_groups=7,original_windows=52,updates=counts,figures=4,
                 standalone_max_mse_error=issue_check(p),seed=42,new_native_denoises=0,new_confirmation_opened=0,
                 scripts={k:filestamp(HERE/k) for k in ("auxiliary.py","run_learned.py","verify_learned.py","issue_learned.py")})
    (HERE/"verification.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print(json.dumps(summary,indent=2,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
