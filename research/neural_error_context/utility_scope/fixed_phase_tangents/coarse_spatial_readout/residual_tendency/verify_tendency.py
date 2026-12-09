"""Verify equal training slots and replay actual target-free tendency issuance."""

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
from run_tendency import ANCHOR, COVERAGE, DIRECT, HERE, OUT, STEPS
from train_full_field import OUT as OLD_SOURCE


MEAN="mean_tendency"


def verify():
    receipts=sorted(OUT.rglob("receipt.json"))
    count=0
    for p in receipts:
        r=json.loads(p.read_text())
        assert r["new_native_denoises"]==r["new_confirmation_opened"]==0
        assert all(filestamp(p.parent/f)==s for f,s in r["products"].items())
        if (p.parent/"train.csv").exists():
            q=pd.read_csv(p.parent/"train.csv")
            assert q["update"].tolist()==list(range(1,385)) and np.isfinite(q.to_numpy()).all()
            assert q.loc[0,"energy"]==0 and q.loc[1,["encoder_gradient","cell_gradient","decoder_gradient"]].min()>0
            count+=1
        if "matched_slots" in r:
            assert r["matched_slots"]==filestamp(COVERAGE/"replication"/str(r["seed"])/str(r["held_group"])/"slots.csv")
        if "real_first_output_max_difference" in r:
            assert r["real_first_output_max_difference"]<=1e-9
    assert count==28
    return count


def issued_identity(scored):
    setup()
    torch.set_num_threads(4)
    raw,rows,_=numeric_inputs()
    name,p=next(development(Support()))
    assert name=="strong"
    a=rows.iloc[1]
    idx=slice(1,2)
    known=raw["predictions"]
    data=dict(observed=raw["x"][idx],native=known["native"][idx],history=known["spatial_history"][idx],
              anchor=p["center"][idx].cpu(),rate=torch.as_tensor(rows.rate.to_numpy()[idx]))
    w=OUT/str(int(a.group))/MEAN/"step384.pt"
    with tempfile.TemporaryDirectory(prefix="dipred-tendency-audit-") as tmp:
        inp=Path(tmp)/"physical_inputs.pt"
        dest=Path(tmp)/"forecast.pt"
        torch.save(data,inp)
        subprocess.run([sys.executable,str(HERE/"issue_tendency.py"),str(inp),str(w),str(dest),"--mode","mean",
                        "--input-sha",filestamp(inp)],check=True)
        outcome=torch.load(dest,map_location="cpu",weights_only=True)
    assert outcome["extra_native_denoises"]==0 and outcome["weights"]==filestamp(w)
    target=p["truth"][idx].cpu()
    truth=(target-outcome["point"]).square().mean((1,3,4)).numpy().reshape(-1)
    x=scored[(scored.file.eq(a.file))&(scored.origin.eq(a.origin))&(scored.rate.eq(a.rate))
             &scored.checkpoint.eq(384)&scored.seed.eq(42)&scored.arm.eq(MEAN)].sort_values("lead")
    assert len(x)==20
    np.testing.assert_allclose(truth,x.mse,rtol=4e-5,atol=2e-8)
    return float(np.abs(truth-x.mse).max())


def graph(p):
    roots=OUT/"figures"
    roots.mkdir(exist_ok=True)
    bank=pd.read_csv(OLD_SOURCE/"scores"/"42"/"numeric_strong"/"leads.csv.gz")
    bank=bank[bank.arm.isin(("native","simple_refit"))]
    p=pd.concat((p,bank),ignore_index=True)
    k=["checkpoint","rate","lead","arm"]
    c=files(p,k,("mse",)).groupby(level=k).mean().reset_index()
    for arm,group in (("native","native_mse"),(ANCHOR,"anchor_mse")):
        base=c[c.arm.eq(arm)][k[:-1]+["mse"]].rename(columns={"mse":group})
        c=c.merge(base,on=k[:-1],validate="many_to_one")
    c=c.assign(vs_native=100*(1-c.mse/c.native_mse),vs_spatial=100*(1-c.mse/c.anchor_mse))
    c.to_csv(roots/"curves.csv",index=False)
    labels={"native":("Native DiPred","#777777"),"simple_refit":("SimpleRes","#ad72ad"),
            ANCHOR:("Frozen strong spatial","#292929"),DIRECT:("Direct residual readout","#d97800"),
            MEAN:("Mean tendency readout","#007a9e")}
    for rate,g in c[c.checkpoint.eq(384)].groupby("rate"):
        for m,s in (("mse","Physical velocity MSE"),("vs_native","MSE reduction vs Native (%)"),
                    ("vs_spatial","MSE reduction vs frozen spatial (%)")):
            fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
            for a,(name,color) in labels.items():
                if m=="vs_spatial" and a in ("native","simple_refit"):
                    continue
                r=g[g.arm.eq(a)].sort_values("lead")
                assert r.lead.tolist()==list(range(1,21))
                ax.plot(r.lead,r[m],label=name,color=color,lw=1.55,marker="o",ms=2.3)
            if m=="mse":
                ax.set_yscale("log")
            else:
                ax.axhline(0,linewidth=.6,color="#777777")
            ax.set(xlabel="Forecast frame",ylabel=s,xticks=[1,5,10,15,20],xlim=(.8,20.2))
            ax.grid(axis="y",alpha=.19)
            ax.legend(ncol=2,fontsize=8,frameon=False)
            out=roots/f"rate{rate}_{m}.png"
            fig.savefig(out,dpi=150)
            plt.close(fig)
            with Image.open(out) as image:
                assert image.size==(1500,600)
    save(roots,code=filestamp(__file__),figures=6,frames=20,
         new_native_denoises=0,new_confirmation_opened=0)


def run():
    count=verify()
    p=pd.read_csv(OUT/"replication"/"all_leads.csv.gz")
    assert len(p)==52*3*20*len(STEPS)*3 and set(p.seed)=={42,7,109}
    keys=["group","file","origin","rate","boundary","checkpoint","seed","arm"]
    assert not p.duplicated(keys+["lead"]).any() and p.groupby(keys).lead.nunique().eq(20).all()
    graph(p)
    result=dict(heads=count,total_updates=count*384,standalone_mean_mse_max_difference=issued_identity(p),
                seeds=[42,7,109],physical_windows=52,groups=7,figures=6,new_native_denoises=0,new_confirmation_opened=0,
                scripts={f:filestamp(HERE/f) for f in ("run_tendency.py","replicate_mean_tendency.py",
                                                      "verify_tendency.py","issue_tendency.py")})
    (HERE/"verification.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(result,indent=2,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
