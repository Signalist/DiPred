"""Pair stride-one and stride-twenty runs on the very same 200-frame targets."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .train import CFG,OUT
from .analyze import grouped


def run():
    rows=[];surv=[]
    for role in ("selection","assessment"):
        files={}
        for mode in ("long","frame"):
            tr=pd.read_csv(OUT/mode/"trajectory.csv.gz")
            tr=tr[tr.role==role]
            table=grouped(tr,["arm","file"]).pivot(index="file",columns="arm",values="mse")
            files[mode]=table
            state=pd.read_csv(OUT/mode/(role+"-stability.csv"))
            state.first_invalid=state.first_invalid.replace(0,201)
            end=state.groupby(["arm","seed","file"]).first_invalid.min()
            for (arm,seed),sub in end.groupby(level=[0,1]):
                for t in range(1,201):
                    surv.append(dict(mode=mode,role=role,arm=arm,seed=seed,lead=t,
                                     finite_files=int((sub>t).sum()),total_files=len(sub)))
        assert files["frame"].index.equals(files["long"].index)
        t20=files["long"]["Native"].to_numpy()
        rng=np.random.default_rng(CFG["bootstrap"]["seed"])
        idx=rng.integers(len(t20),size=(5000,len(t20)))
        for mode,table in files.items():
            for arm in table.columns:
                if "/" in arm:
                    continue
                a=table[arm].to_numpy()
                row=dict(role=role,mode=mode,arm=arm,physical_mse=a.mean(),reference="Native stride 20",
                         files=len(a),nonfinite_files=(~np.isfinite(a)).sum())
                if np.isfinite(a).all():
                    effect=100*(1-a[idx].mean(1)/t20[idx].mean(1))
                    row.update(gain=100*(1-a.mean()/t20.mean()),lo=np.quantile(effect,.025),hi=np.quantile(effect,.975))
                rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"rollout-comparison.csv",index=False)
    survival=pd.DataFrame(surv)
    survival.to_csv(OUT/"stability-curve.csv.gz",index=False)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for mode,names in (("long",{"Native":"Native, 20-frame blocks","closed_Tangent-physical@closed":"Tangent, block feedback"}),
                       ("frame",{"Native":"Native, stride one","FrameDirect@open":"FrameDirect, open",
                                 "FrameDirect@closed":"FrameDirect, feedback"})):
        data=pd.read_csv(OUT/mode/"lead.csv.gz")
        d=grouped(data[(data.role=="assessment")&data.arm.isin(names)],["arm","lead"])
        for name,g in d.groupby("arm"):
            ax.plot(g.lead,1e6*g.mse,label=names[name],linewidth=1.3)
    ax.set_yscale("log");ax.set(xlabel="Forecast lead",ylabel="Physical MSE (×10⁻⁶)",xlim=(1,200))
    ax.legend(fontsize=7);ax.grid(alpha=.2)
    for (arm,seed),g in survival[(survival["mode"]=="frame")&(survival.role=="assessment")&
                                  (survival.arm=="FrameTangent@closed")].groupby(["arm","seed"]):
        bx.step(g.lead,100*g.finite_files/g.total_files,where="post",label=f"Seed {seed}")
    bx.set(xlabel="Forecast lead",ylabel="Files with both origins finite (%)",xlim=(1,200),ylim=(-2,102),
           title="Single-frame tangent feedback")
    bx.legend(fontsize=8);bx.grid(alpha=.2)
    fig.savefig(OUT/"figures/200-strides-stability.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    run()
