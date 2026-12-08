"""Plot actual forecast risk and the offline accumulated error components."""

from fit_driven import BASE, OUT as FIT, ROOT

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from audit_accumulation import OUT as ACCUMULATION
from fit_horizon_state import save_receipt
from probe_innovations import OUT as INNOVATION
from score_components import checked

OUT = ROOT/"innovation_figures"
LEGEND = {"native":"Native DiPred", BASE:"Frozen source blend", "driven_recurrent":"Driven recurrent head",
          "native_signed_residual":"Direct residual probe", "native_signed_innovation":"Innovation rollout"}


def render_error(reading, path):
    assert reading.lead.tolist() == list(range(1,21))
    f, ax = plt.subplots(figsize=(10,4),constrained_layout=True)
    labels = {"total_error":"Total", "seed_power":"Propagated initial error",
              "persistent_power":"Propagated time-mean innovation error",
              "changing_power":"Propagated time-varying innovation error", "cross":"Combined cross-terms"}
    for col,label in labels.items():
        ax.plot(reading.lead,reading[col],label=label,lw=1.65,marker="o",ms=2)
    ax.axhline(0,color="#666",lw=.6)
    ax.set(xticks=(1,4,8,12,16,20),xlabel="Forecast frame",
           ylabel="Coarse residual error terms ((m/s)²)")
    ax.legend(fontsize=8,ncol=2,frameon=False)
    f.savefig(path,dpi=150)
    plt.close(f)


def run():
    OUT.mkdir(exist_ok=True)
    legal = checked(INNOVATION,"physical_leads.csv.gz")
    native = checked(FIT/"42_240","physical_leads.csv.gz").query('arm=="native"')
    scores = pd.concat((legal[legal.arm.isin(LEGEND)],native),ignore_index=True)
    components = checked(ACCUMULATION,"error_by_lead.csv")
    components["cross"] = components[["seed_x_persistent","seed_x_changing","persistent_x_changing"]].sum(axis=1)
    rows = []
    for (scope,rate),p in scores.groupby(["scope","rate"]):
        m = p.groupby(["arm","lead","file"]).mse.mean().groupby(level=[0,1]).mean().unstack("arm")
        assert m.index.tolist() == list(range(1,21))
        render(m,LEGEND,OUT/f"{scope}_{rate}")
        rows.append(m.reset_index().assign(scope=scope,rate=rate))
        values = components[components.scope.eq(scope)&components.rate.eq(rate)].sort_values("lead")
        render_error(values,OUT/f"{scope}_{rate}_accumulated.png")
    pd.concat(rows,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    imgs = list(OUT.glob("*.png"))
    assert len(imgs)==12 and all(Image.open(image).size==(1500,600) for image in imgs)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),forecast=sha_file(INNOVATION/"receipt.json"),
                 accumulation=sha_file(ACCUMULATION/"receipt.json"),new_native_denoises=0)


if __name__ == "__main__":
    run()
