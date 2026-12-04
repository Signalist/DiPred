"""Physical scores, with trajectories as the unit of paired uncertainty."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from research.residual_mechanism.analyze import reductions,grouped,with_geometry
from .score import ROLES,BASELINES
from .train import CFG,OUT,PRIOR,read_json


def pair(table,refs):
    d=table.groupby(["file","arm"]).mse.mean().unstack()
    assert not d.isna().any().any()
    idx=np.random.default_rng(731).integers(len(d),size=(5000,len(d)))
    rows=[]
    for arm in d:
        for ref in refs:
            if arm==ref or arm.startswith("increment-from") or arm.endswith(("-inherited","-immediate")):
                continue
            a,b=d[arm].to_numpy(),d[ref].to_numpy()
            gain=100*(1-a.mean()/b.mean())
            boot=100*(1-a[idx].mean(1)/b[idx].mean(1))
            omit=np.arange(len(a))!=np.argmax(abs(b-a))
            rows.append(dict(arm=arm,ref=ref,n=len(a),wins=(a<b).sum(),gain=gain,
                             lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),
                             omit_largest_gain=100*(1-a[omit].mean()/b[omit].mean())))
    return pd.DataFrame(rows)


def plot_curves(folder,role,arms):
    data=pd.read_csv(folder/"lead.csv.gz")
    d=data[data.role==role].groupby(["lead","arm"]).mse.mean().unstack()
    for rate in (False,True):
        fig,ax=plt.subplots(figsize=(10,4),layout="constrained")
        for arm in arms:
            v=100*(1-d[arm]/d.Native) if rate else 1e6*d[arm]
            ax.plot(d.index,v,label=arm.replace("-physical",""),lw=1.5,marker="." if len(d)==20 else None)
        ax.legend(ncol=3,fontsize=8)
        ax.set(xlim=(1,len(d)),xlabel="Forecast lead (frames)",ylabel="MSE reduction vs Native (%)" if rate else "Physical MSE (×10⁻⁶)",
               title=f"{folder.name} / {role}")
        ax.grid(alpha=.2)
        fig.savefig(OUT/"figures"/(folder.name+"-"+role+("-rate" if rate else "-mse")+".png"),dpi=160)
        plt.close(fig)


def summarize(proto,roles):
    folder=OUT/proto
    result={k:[] for k in ("trajectory","lead","seeds","summary","paired")}
    for role in roles:
        tr,lead,_=reductions(folder/(role+"-raw.csv.gz"))
        refs=["Native","Response-physical","SimpleRes-physical","Wide-physical","SimpleRes-standard","direct-only"] if proto!="long" else ["Native","Response-physical-open","SimpleRes-physical-open","SimpleRes-physical-closed"]
        tables=[tr,lead,grouped(tr,["arm","seed"]),grouped(tr,["arm","channel"]),pair(tr,refs)]
        for (key,items),t in zip(result.items(),tables):
            t["role"]=role
            items.append(t if key=="paired" else with_geometry(t))
        print("reduced",proto,role,flush=True)
    for key,items in result.items():
        pd.concat(items).to_csv(folder/(key+".csv"+(".gz" if key in ("trajectory","lead") else "")),index=False,float_format="%.12g")
    arms=(["Native","SimpleRes-physical","Wide-physical","Response-physical","Filter-physical","Mispaired-physical"] if proto!="long" else
          ["Native","Response-physical-open","Response-physical-closed","SimpleRes-physical-open","SimpleRes-physical-closed"])
    for role in (["assessment","cross22","foil","fresh"] if proto=="cross" else ["assessment"]):
        plot_curves(folder,role,arms)


def diagnostics():
    rows=[]
    for proto,roles in ROLES.items():
        def diag(role):
            t=pd.read_csv(OUT/proto/(role+"-diagnostics.csv"))
            return t.groupby(["file","mode"]).mean(numeric_only=True).groupby("mode").mean()
        fit=diag("fit")
        for role in roles:
            d=diag(role)
            coef=fit["dot"]/fit.defect_energy
            d["increment_fit_coef"]=coef
            d["increment_gain"]=100*(2*coef*d["dot"]-coef**2*d.defect_energy)/d.inc_energy
            d["increment_cosine"]=d["dot"]/(d.inc_energy*d.defect_energy)**.5
            d["prev_true_gain"]=100*(1-d.inc_energy/d.residual_energy)
            d["observed_gain"]=100*(1-d.hist_after/d.hist_before)
            rows.append(d.assign(protocol=proto,role=role).reset_index())
    pd.concat(rows).to_csv(OUT/"diagnostics.csv",index=False)
    z=np.load(OUT/"cross/field.npz")
    fig,axes=plt.subplots(2,3,figsize=(11,5),layout="constrained")
    for ax,k,label in zip(axes.flat,["base","new_error","defect","error","response","correction"],
                          ["Backbone u","True change in residual","Estimated one-step defect","True residual","Learned defect response","Total predicted correction"]):
        m=abs(z[k]).max()
        im=ax.imshow(z[k],cmap="RdBu_r",vmin=-m,vmax=m)
        ax.set_title(label,fontsize=10);ax.axis("off")
        fig.colorbar(im,ax=ax,shrink=.82)
    fig.suptitle(f"{z['trajectory']} | origin {z['start']} | lead 10 | physical u, individual color scales")
    fig.savefig(OUT/"figures/field.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout="constrained")
    for i,proto in enumerate(ROLES):
        for j,role in enumerate(["fit","selection"]):
            ax=axes[i,j]
            for arm in ["SimpleRes-physical","Wide-physical","Response-physical","Response-standard","Filter-physical"]:
                folder=PRIOR if arm in BASELINES else OUT
                hist=[read_json(folder/proto/str(seed)/"training.json")["methods"][arm]["history"] for seed in CFG["seeds"]]
                values=np.asarray([[np.mean(step[role]) for step in trace] for trace in hist])
                ax.plot([step["step"] for step in hist[0]],values.mean(0)*1e6,label=arm,marker=".")
            ax.set(title=proto+" "+role,xlabel="Optimizer updates",ylabel="Physical MSE (×10⁻⁶)")
    axes[0,0].legend(fontsize=7)
    fig.savefig(OUT/"figures/learning.png",dpi=150);plt.close(fig)


if __name__=="__main__":
    import sys
    (OUT/"figures").mkdir(exist_ok=True)
    if sys.argv[1]=="long":
        summarize("long",["selection","assessment"])
    else:
        for proto,roles in ROLES.items():
            summarize(proto,roles)
        diagnostics()
