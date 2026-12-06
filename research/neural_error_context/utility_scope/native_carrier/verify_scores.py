"""Verify archived conditional physical leads and render the measured comparisons."""

import json
from pathlib import Path
import struct

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from carrier_probe import CENTRES, HERE, REFERENCES
from kinematics_data import digest

LABELS = {"previous":"Residual persistence","observed":"Observed transport","native":"Native transport",
          "history":"History transport","reversed":"Time-reversed Native"}


def figure(data, lag, destination):
    q = data.query('centre=="simple_refit" and domain=="source" and stratum=="transition"')
    q = q[q.arm.isin(LABELS) & q.normalization.eq("same_rms") & q.lag.eq(lag)]
    by = q.groupby(["file","rate","lead","arm"]).mse.mean().groupby(level=["file","lead","arm"]).mean()
    scores = by.groupby(level=["lead","arm"]).mean().unstack()
    assert scores.index.tolist()==list(range(lag+1,21))
    plt.rcParams.update({"axes.spines.right":False,"axes.spines.top":False,"font.size":9})
    colors = ("#5d6473","#309091","#c85328","#225ea8","#9174b4")
    for view in ("mse","gain"):
        fig,ax = plt.subplots(figsize=(10,4),dpi=160)
        for (option,label),color in zip(LABELS.items(),colors):
            value = scores[option]*1e6 if view=="mse" else 100*(1-scores[option]/scores.previous)
            ax.plot(scores.index,value,marker="o",markersize=2.6,linewidth=1.55,color=color,label=label)
        ax.set_title(f"Measured transitions · supplied residual {lag} frame{'s' if lag>1 else ''} earlier",
                     loc="left",fontweight="bold")
        ax.set_xlabel("Physical forecast lead")
        ax.set_ylabel("Physical MSE × $10^6$" if view=="mse" else "MSE gain vs persistence (%)")
        ax.set_xticks(scores.index)
        ax.grid(axis="y",color="#dddddd",linewidth=.55)
        ax.legend(frameon=False,ncol=3,loc="best",fontsize=8.5)
        fig.subplots_adjust(left=.09,right=.985,bottom=.15,top=.87)
        path = destination/f"measured_transition_lag{lag}_{view}.png"
        fig.savefig(path,facecolor="white")
        plt.close(fig)
        with path.open("rb") as f:
            width,height = struct.unpack(">II",f.read(24)[16:24])
        assert 2*width==5*height


def main():
    scores = HERE/"scores"
    r = json.loads((scores/"receipt.json").read_text())
    assert r["source"]==digest(HERE/"carrier_probe.py") and r["native_calls"]==0
    assert r["diagnostic_only_use_truth_previous"] and r["confirmed_records_opened"]==0
    total = 0
    for panel,n in (("activity",42),("canonical",372)):
        output = scores/panel
        data = pd.read_csv(output/"physical_leads.csv.gz",low_memory=False)
        assert len(data)==n*len(CENTRES)*2*(2+len(REFERENCES))*35
        assert len(data)==r["panels"][panel]["physical_records"]
        assert np.isfinite(data[["mse","energy","dot"]]).all().all()
        assert data.groupby("lag").lead.apply(lambda p: sorted(p.unique())).to_dict()=={
            1:list(range(2,21)),4:list(range(5,21))}
        assert ((data.mse-data.energy+2*data["dot"])[data.arm.eq("zero")]>=0).all()
        file_keys = ["role","domain","stratum","centre","lag","normalization","rate","file","arm"]
        match = data.sort_values("arm").copy()
        match["recover"] = match.mse-match.energy+2*match["dot"]
        stats = match.groupby(file_keys)[["mse","energy","dot","recover"]].mean()
        archives = pd.read_csv(output/"files.csv").set_index(file_keys).sort_index()
        assert archives.index.equals(stats.index)
        assert np.allclose(archives[["mse","energy","dot"]],stats[["mse","energy","dot"]],atol=1e-12,rtol=1e-10)
        truth = stats.recover.unstack("arm")
        base = truth["zero"].to_numpy()[:,None]
        assert np.allclose(base,truth.to_numpy(),rtol=3e-6,atol=2e-9)
        energy = stats.reset_index().query('normalization=="same_rms"').set_index(file_keys).energy.unstack("arm")
        base = energy["previous"].to_numpy()[:,None]
        assert np.allclose(base,energy.drop(columns="zero").to_numpy(),rtol=4e-6,atol=3e-9)
        n_passed = pd.read_csv(output/"paired.csv").query(
            'normalization=="same_rms" and reference in ["history","reversed","previous"]'
        ).groupby(["domain","stratum","centre","lag"]).gain.min().ge(1).sum()
        assert n_passed==0
        if panel=="activity":
            for lag in (1,4):
                figure(data,lag,output)
        total += len(data)
    print(f"Verified {total} actual conditional lead scores, exact physical lead coverage, "
          "same-energy controls and four 5:2 figures.")


if __name__=="__main__":
    main()
