"""Validate group-held comparability and render real 20-lead numerical curves."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd

from fit_phase import save, trusted
from score_innovation_assay import files
from stage_refinement_fields import filestamp

from fit_anchor_match import FIELD_FIT, HERE, OUT, SEED, STEPS, STRONG, WEAK


ALMS={
    "native":("Native DiPred","#777777"),
    "simple_refit":("SimpleRes","#985aab"),
    "frozen_spatial":("Strong spatial reference","#222222"),
    STRONG:("Trained on strong reference","#0075aa"),
    WEAK:("Trained on midpoint reference","#da8000"),
    "source":("Earlier numerical source training","#308360"),
}


def run():
    stamps=trusted(OUT,"paired.csv")
    assert stamps["code"]==filestamp(HERE/"fit_anchor_match.py")
    assert stamps["protocol"]==filestamp(HERE/"PROTOCOL.md")
    fold_files=[]
    seen=set()
    fit_count=0
    for p in sorted(OUT.glob("*/leads.csv.gz")):
        fold=trusted(p.parent,p.name)
        trusted(p.parent,"draws.csv")
        held=fold["held_group"]
        assert held not in seen and held not in set(fold["source_groups"])
        seen.add(held)
        assert fold["held_windows"]+fold["source_windows"]==52
        draws=pd.read_csv(p.parent/"draws.csv",header=None)
        assert draws.shape==(384,4) and draws.max().max()<fold["source_windows"]
        q=pd.read_csv(p)
        assert set(q.group)=={held} and set(q.checkpoint)==set(STEPS)
        origins=["group","file","rate","origin","boundary","seed","arm","checkpoint"]
        assert not q.duplicated(origins+["lead"]).any()
        assert q.groupby(origins).lead.nunique().eq(20).all()
        assert len(q[q.arm.eq("frozen_spatial")])==fold["held_windows"]*20*len(STEPS)
        for a in (STRONG,WEAK):
            loc=p.parent/a
            r=trusted(loc,"train.csv")
            assert r["loss_scale"]==fold["shared_loss_scale"]
            l=pd.read_csv(loc/"train.csv")
            assert l["update"].tolist()==list(range(1,STEPS[-1]+1))
            assert l.loc[0,"energy"]==0 and l.loc[1,["encoder_gradient","decoder_gradient","state_gradient"]].min()>0
            assert np.isfinite(l.to_numpy()).all()
            for s in STEPS:
                trusted(loc,f"step{s}.pt")
            fit_count+=1
        fold_files.append(q)
    assert len(seen)==7 and fit_count==14
    p=pd.concat(fold_files,ignore_index=True)
    for f in OUT.glob("*/leads.csv.gz"):
        stamp=trusted(f.parent,f.name)
        assert set(stamp["source_groups"])==seen-{stamp["held_group"]}
    assert p.file.nunique()==13
    ref=FIELD_FIT/"scores"/str(SEED)/"numeric_strong"
    trusted(ref,"leads.csv.gz")
    assert stamps["base_prediction"]==filestamp(ref/"receipt.json")
    official=pd.read_csv(ref/"leads.csv.gz")
    key=["group","file","rate","origin","boundary","seed","checkpoint","lead"]
    comparisons=p[p.arm.eq("frozen_spatial")].merge(official[official.arm.eq("frozen_spatial")],
               on=key,validate="one_to_one")
    assert len(comparisons)==52*20*len(STEPS)
    np.testing.assert_allclose(comparisons.mse_x,comparisons.mse_y,rtol=6e-6,atol=7e-9)
    arms=official[official.arm.isin(["native","simple_refit","empty_recurrent"])]
    all_=pd.concat([p,arms.replace({"arm":{"empty_recurrent":"source"}})],ignore_index=True)
    all_=all_[all_.checkpoint.eq(STEPS[-1])]
    k=["rate","lead","arm"]
    data=files(all_,k,("mse",)).groupby(level=k).mean().reset_index()
    nr=data[data.arm.eq("native")].rename(columns={"mse":"native_mse"})
    data=data.merge(nr[k[:2]+["native_mse"]],on=k[:2],validate="many_to_one")
    data["native_gain_pct"]=100*(1-data.mse/data.native_mse)
    dest=OUT/"figures"
    dest.mkdir(exist_ok=True)
    data.to_csv(dest/"curves.csv",index=False)
    for rate,q in data.groupby("rate"):
        for metric,ylab in (("mse","Physical velocity MSE"),("native_gain_pct","MSE reduction vs Native (%)")):
            fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
            for a,(label,color) in ALMS.items():
                t=q[q.arm.eq(a)].sort_values("lead")
                assert t.lead.tolist()==list(range(1,21))
                ax.plot(t.lead,t[metric],label=label,color=color,lw=1.5,marker="o",ms=2)
            if metric=="mse":
                ax.set_yscale("log")
            else:
                ax.axhline(0,color="#777777",lw=.6)
            ax.set(xlabel="Forecast frame",ylabel=ylab,xticks=[1,5,10,15,20],xlim=(.8,20.2))
            ax.grid(axis="y",alpha=.2)
            ax.legend(ncol=2,frameon=False,fontsize=8)
            img=dest/f"rate{rate}_{metric}.png"
            fig.savefig(img,dpi=150)
            plt.close(fig)
            with Image.open(img) as probe:
                assert probe.size==(1500,600)
    save(dest,code=filestamp(__file__),fit_count=fit_count,updates=fit_count*384,
         original_files=13,physical_windows=52,held_groups=7,complete_leads=20,
         new_native_denoises=0,new_confirmation_opened=0)
    print("Verified 14 training heads, seven held Reynolds groups, and exact strong-baseline parity.",flush=True)


if __name__=="__main__":
    run()
