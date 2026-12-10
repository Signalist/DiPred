"""Compare original and correctly bound measured training under identical held targets."""
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from bind_outer_mean import OUT as ANCHORS,load_outer
from fit_outer import OUT as CORRECTED
from fit_rotating import FIXED,OUT as REFERENCE,ROOT
from issue_centres import load_centres
from run_innovations import read_json
from sampling_context.score_context import boot,gain

OUT=ROOT/"outer_comparison"


def main():
    OUT.mkdir(exist_ok=True)
    old=REFERENCE/"screen/physical_leads.csv.gz"
    new=CORRECTED/"physical_leads.csv.gz"
    for q in (old,new):
        assert read_json(q.parent/"receipt.json")["products"][q.name]==sha_file(q)
    cols=["file","group","rate","origin","boundary","lead","arm","checkpoint","mse","dynamic"]
    a,b=(pd.read_csv(z).query("modality=='measured'")[cols] for z in (old,new))
    t=a.merge(b,on=cols[:-2],suffixes=("_old","_outer"),validate="one_to_one")
    assert len(t)==len(a)==len(b)
    base=t[t.arm.eq(FIXED)]
    assert base.mse_old.eq(base.mse_outer).all()
    shift=[]
    for (step,g),q in t.groupby(["checkpoint","arm"]):
        for metric in ("mse","dynamic"):
            z=q.groupby(["group","file"])[[metric+"_outer",metric+"_old"]].mean()
            shift.append(dict(update=step,arm=g,metric=metric,**boot(z,gain)))
    tab=pd.DataFrame(shift)
    tab.to_csv(OUT/"score_change.csv",index=False)

    measurements=pd.read_csv(CORRECTED/"measured_window_utility.csv")
    costs=[]
    for (step,arm,split),r in measurements.groupby(["step","arm","split"]):
        y=r.groupby(["group","file"])[["after","before","dot","energy"]].mean()
        v=y.mean()
        costs.append(dict(step=step,arm=arm,split=split,**boot(y[["after","before"]],gain),
                          twice_alignment_pct=200*v["dot"]/v.before,energy_pct=100*v.energy/v.before))
    pd.DataFrame(costs).to_csv(OUT/"source_vs_held.csv",index=False)
    c=load_centres("measured")
    q=c["anchor"]+c["mean_native"]
    raw=c["anchor"]+c["mean_history"]
    parts=[]
    for fold in range(3):
        x=load_outer(fold)
        for i in [*x["fit"],*x["held"]]:
            role="source" if i in x["fit"] else "held"
            for side,v in (("native",q),("pure",raw)):
                rmse=(x[side][i]-v[i]).square().mean().sqrt().item()
                parts.append(dict(fold=fold,file=c["rows"][i]["file"],rate=c["rows"][i]["rate"],
                                  index=i,arm=side,split=role,reference_displacement_rms=rmse))
    p=pd.DataFrame(parts)
    assert p.query("split=='held'").reference_displacement_rms.eq(0).all()
    p.to_csv(OUT/"reference_shift.csv",index=False)
    print(tab.query("metric=='mse'")[["update","arm","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),initial=sha_file(old.parent/"receipt.json"),
          corrected=sha_file(new.parent/"receipt.json"),anchor=sha_file(ANCHORS/"receipt.json"),native_denoises=0,
          products={v.name:sha_file(v) for v in OUT.iterdir() if v.name!="receipt.json"}))


if __name__=="__main__":
    main()
